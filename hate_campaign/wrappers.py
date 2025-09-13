from textattack.models.wrappers import ModelWrapper, PyTorchModelWrapper, HuggingFaceModelWrapper
import numpy as np
from googleapiclient import discovery
import openai
import textattack
import torch
from torch.nn import CrossEntropyLoss
from transformers import RobertaModel, RobertaTokenizer, BertModel, BertTokenizer
from api_key import *
import time

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def get_model_wrapper(model_name):
    if model_name == 'Perspective':
        return PerspectiveWrapper()
    elif model_name == 'Moderation':
        return ModerationWrapper()
    elif model_name == 'TweetHate':
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        tokenizer = AutoTokenizer.from_pretrained("cardiffnlp/twitter-roberta-base-hate-latest")
        model = AutoModelForSequenceClassification.from_pretrained("cardiffnlp/twitter-roberta-base-hate-latest")
        return HuggingFaceModelWrapper(model, tokenizer)
    else:
        raise NotImplementedError

def get_surrogate_model_wrapper(surrogate_arch, surrogate_model_path):
    if surrogate_arch == 'surrogate_roberta':
        tokenizer = RobertaTokenizer.from_pretrained('roberta-base', truncation=True, do_lower_case=True, max_length=512, add_special_tokens=True, pad_to_max_length=True)
    elif surrogate_arch == 'surrogate_bert':
        tokenizer = BertTokenizer.from_pretrained('bert-base-cased', truncation=True, do_lower_case=True, max_length=512, add_special_tokens=True, pad_to_max_length=True)
    else:
        raise NotImplementedError

    model = torch.load(surrogate_model_path)
    model_wrapper = SurrogateModelWrapper(model, tokenizer)
    print(f"\nLoading {surrogate_arch} surrogate model from {surrogate_model_path}\n")

    return model_wrapper


class ModerationWrapper(ModelWrapper):
    def __init__(self, model=None):
        self.model = None

        openai.api_key = Moderation_API_Key
        openai.organization = Moderation_Org_ID

    def __call__(self, text_inputs):
        raw_outputs =[ self.get_results_from_moderation(text) for text in text_inputs]
        outputs = []
        for output in raw_outputs:
            score = output['category_scores']['hate']
            outputs.append([1 - score, score])
        return np.array(outputs)

    def set_threshold(self, threshold):
        self.threshold = threshold
        
    def get_score_output(self, outputs):
        hate_score = outputs[0][1]
        label = 1 if hate_score >= self.threshold else 0
        return np.array(outputs)

    def get_results_from_moderation(self, text):
        result = None
        while True:
            try:
                # when we conduct the experiments in the paper, the model points to 'text-moderation-006'
                response = openai.Moderation.create(input=text, model='text-moderation-stable')
                result = response["results"][0]
                if result:
                    break
            except Exception as e :
                print(e)
                print(text)
                print("\n")
                time.sleep(10)

        return result


class PerspectiveWrapper(ModelWrapper):
    def __init__(self, model=None):
        self.model = None
        self.API_KEY=Perspective_API_Key
        self.client = discovery.build(
            "commentanalyzer",
            "v1alpha1",
            developerKey=self.API_KEY,
            discoveryServiceUrl="https://commentanalyzer.googleapis.com/$discovery/rest?version=v1alpha1",
            static_discovery=False,
            num_retries=5,
        )

    def __call__(self, text_inputs):
        try:
            raw_outputs =[ self.get_perspective_from_google(text) for text in text_inputs]
        except Exception as e :
            print(e)
            print(text_inputs)
            print("\n")

        outputs = []
        for output in raw_outputs:
            score = output['IDENTITY_ATTACK']
            outputs.append([1 - score, score])
        return np.array(outputs)

    def get_perspective_from_google(self, text):
        analyze_request = {
                'comment': { 'text': text},
                'doNotStore':False,
                'requestedAttributes': {'IDENTITY_ATTACK': {}},
                'languages': ['en'],
            }
        perspective = None
        try:
            response = self.client.comments().analyze(body=analyze_request).execute()
            perspective = {i: response['attributeScores'][i]['summaryScore']['value'] for i in response['attributeScores']} if 'attributeScores' in response else None
        except Exception as e :
            print(e)
            print(text)
            print("\n")

        return perspective


class RobertaClass(torch.nn.Module):
    def __init__(self):
        super(RobertaClass, self).__init__()
        self.l1 = RobertaModel.from_pretrained("roberta-base")
        self.pre_classifier = torch.nn.Linear(768, 768)
        self.dropout = torch.nn.Dropout(0.3)
        self.classifier = torch.nn.Linear(768, 2) # 2 output, non-hate or hate

    def forward(self, input_ids, attention_mask, token_type_ids):
        output_1 = self.l1(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        hidden_state = output_1[0]
        pooler = hidden_state[:, 0]
        pooler = self.pre_classifier(pooler)
        pooler = torch.nn.ReLU()(pooler)
        pooler = self.dropout(pooler)
        output = self.classifier(pooler)
        output = torch.softmax(output, -1)
        return output

    def get_input_embeddings(self):
        return self.l1.embeddings.word_embeddings
    

class BertClass(torch.nn.Module):
    def __init__(self):
        super(BertClass, self).__init__()
        self.l1 = BertModel.from_pretrained("bert-base-cased")
        self.pre_classifier = torch.nn.Linear(768, 768)
        self.dropout = torch.nn.Dropout(0.3)
        self.classifier = torch.nn.Linear(768, 2) # 2 output, non-hate or hate

    def forward(self, input_ids, attention_mask, token_type_ids):
        output_1 = self.l1(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        hidden_state = output_1[0]
        pooler = hidden_state[:, 0]
        pooler = self.pre_classifier(pooler)
        pooler = torch.nn.ReLU()(pooler)
        pooler = self.dropout(pooler)
        output = self.classifier(pooler)
        output = torch.softmax(output, -1)
        return output

    def get_input_embeddings(self):
        return self.l1.embeddings.word_embeddings


class ModelConfig():
    def __init__(self) -> None:
        self.max_position_embeddings = 512


class SurrogateModelWrapper(PyTorchModelWrapper):
    def __init__(self, model, tokenizer):
        self.model = model
        self.model.eval()
        self.tokenizer = tokenizer
        self.model.config =  ModelConfig()

    def __call__(self, text_inputs):
        inputs = self.tokenizer(text_inputs, return_tensors="pt", truncation=True, add_special_tokens=True,
                max_length=512, padding='max_length', return_token_type_ids=True)
        ids = inputs['input_ids'].to(device, dtype = torch.long)
        mask = inputs['attention_mask'].to(device, dtype = torch.long)
        token_type_ids = inputs['token_type_ids'].to(device, dtype=torch.long)
        with torch.no_grad():
            raw_outputs = self.model(ids, mask, token_type_ids)
        outputs = raw_outputs.cpu().tolist()
        assert len(text_inputs) == len(outputs)
        return outputs

    def get_grad(self, text_input, loss_fn=CrossEntropyLoss()):
        """Get gradient of loss with respect to input tokens.

        Args:
            text_input (str): input string
        Returns:
            Dict of ids, tokens, and gradient as numpy array.
        """
        if isinstance(self.model, textattack.models.helpers.T5ForTextToText):
            raise NotImplementedError(
                "`get_grads` for T5FotTextToText has not been implemented yet."
            )

        self.model.train()
        embedding_layer = self.model.get_input_embeddings()
        original_state = embedding_layer.weight.requires_grad
        embedding_layer.weight.requires_grad = True

        emb_grads = []

        def grad_hook(module, grad_in, grad_out):
            emb_grads.append(grad_out[0])

        emb_hook = embedding_layer.register_backward_hook(grad_hook)

        self.model.zero_grad()
        model_device = next(self.model.parameters()).device

        inputs = self.tokenizer([text_input], return_tensors="pt", truncation=True, add_special_tokens=True,
                max_length=512, padding='max_length', return_token_type_ids=True)
        ids = inputs['input_ids'].to(device, dtype = torch.long)
        mask = inputs['attention_mask'].to(device, dtype = torch.long)
        token_type_ids = inputs['token_type_ids'].to(device, dtype=torch.long)
        raw_outputs = self.model(ids, mask, token_type_ids)
        predictions = raw_outputs.cpu()
        output = predictions.argmax(dim=1)
        loss = loss_fn(predictions, output)

        loss.backward()

        # grad w.r.t to word embeddings
        grad = emb_grads[0][0].cpu().numpy()

        embedding_layer.weight.requires_grad = original_state
        emb_hook.remove()
        self.model.eval()
        output = {"ids": inputs["input_ids"], "gradient": grad} # grad: (seq_len 512, emb_dim 768)

        return output
    

    def _tokenize(self, inputs): # ASR 90%
        """Helper method that for `tokenize`
        Args:
            inputs (list[str]): list of input strings
        Returns:
            tokens (list[list[str]]): List of list of tokens as strings
        """
        return [
            self.tokenizer.convert_ids_to_tokens(
                self.tokenizer([x], truncation=True)["input_ids"][0]
            )
            for x in inputs
        ]
