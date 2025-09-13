# -*- coding: utf-8 -*-
# !pip install transformers==3.0.2
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaModel, RobertaTokenizer, BertModel, BertTokenizer
import logging
logging.basicConfig(level=logging.ERROR)
import os 
import argparse
import random
from config import *

from torch import cuda
device = 'cuda' if cuda.is_available() else 'cpu'

# current dir
os.chdir(os.path.dirname(os.path.abspath(__file__)))

train_size = 0.8

class HateData(Dataset):
    def __init__(self, dataframe, tokenizer, max_len):
        self.tokenizer = tokenizer
        self.data = dataframe
        self.text = dataframe.text
        self.scores = torch.Tensor([[1-i, i] for i in dataframe.score.to_list()])
        self.targets = dataframe.y
        self.hate_label = dataframe.hate_label
        self.max_len = max_len

    def __len__(self):
        return len(self.text)

    def __getitem__(self, index):
        text = str(self.text[index])
        text = " ".join(text.split())

        inputs = self.tokenizer.encode_plus(
            text,
            None,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_token_type_ids=True
        )
        ids = inputs['input_ids']
        mask = inputs['attention_mask']
        token_type_ids = inputs["token_type_ids"]


        return {
            'ids': torch.tensor(ids, dtype=torch.long),
            'mask': torch.tensor(mask, dtype=torch.long),
            'token_type_ids': torch.tensor(token_type_ids, dtype=torch.long),
            'targets': torch.tensor(self.targets[index], dtype=torch.float),
            'scores': torch.tensor(self.scores[index], dtype=torch.float),
            'hate_label': self.hate_label[index],
        }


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


def get_loss_function(args):
    if args.loss_function == 'MSE':
        loss_function = torch.nn.MSELoss()
    elif args.loss_function == 'RMSE':
        class RMSELoss(torch.nn.Module):
            def __init__(self, eps=1e-6):
                super().__init__()
                self.mse = torch.nn.MSELoss()
                self.eps = eps
                
            def forward(self,yhat,y):
                loss = torch.sqrt(self.mse(yhat,y) + self.eps)
                return loss
        loss_function = RMSELoss()
    else:
        raise NotImplementedError
    return loss_function

def calcuate_accuracy(preds, targets):
    n_correct = (preds==targets).sum().item()
    return n_correct

def train(model, loss_function, optimizer, epoch, training_loader, args):
    tr_loss = 0
    n_correct = 0
    n_gt_correct = 0
    nb_tr_steps = 0
    nb_tr_examples = 0
    model.train()
    for _, data in tqdm(enumerate(training_loader, 0), total=len(training_loader)):
        ids = data['ids'].to(device, dtype = torch.long)
        mask = data['mask'].to(device, dtype = torch.long)
        token_type_ids = data['token_type_ids'].to(device, dtype = torch.long)
        targets = data['targets'].to(device, dtype = torch.long)
        scores = data['scores'].to(device, dtype = torch.float)
        ground_truth = data['hate_label'].to(device, dtype = torch.long)

        outputs = model(ids, mask, token_type_ids)
        # loss = loss_function(outputs, targets) # original model
        loss = loss_function(outputs, scores) # model stealing attack
        tr_loss += loss.item()
        big_idx = [1 if i[1] > args.THRESHOLD else 0 for i in outputs.data]
        big_idx = torch.Tensor(big_idx).to(device)
        n_correct += calcuate_accuracy(big_idx, targets)
        n_gt_correct += calcuate_accuracy(big_idx, ground_truth)

        nb_tr_steps += 1
        nb_tr_examples+=targets.size(0)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    epoch_loss = tr_loss/nb_tr_steps
    epoch_agreement = (n_correct*100)/nb_tr_examples
    epoch_gt_accu = (n_gt_correct*100)/nb_tr_examples
    print(f"Training Loss: {epoch_loss}")
    print(f"Training Agreement: {epoch_agreement}")
    print(f"Training Accuracy: {epoch_gt_accu}\n")

    return {'epoch': epoch , 'train_loss': epoch_loss, 'train_aggrement': epoch_agreement, 'train_acc': epoch_gt_accu}

def valid(model, loss_function, testing_loader, args):
    model.eval()
    n_correct = 0; n_gt_correct=0; tr_loss=0; nb_tr_steps=0; nb_tr_examples=0
    with torch.no_grad():
        for _, data in tqdm(enumerate(testing_loader, 0), total=len(testing_loader)):
            ids = data['ids'].to(device, dtype = torch.long)
            mask = data['mask'].to(device, dtype = torch.long)
            token_type_ids = data['token_type_ids'].to(device, dtype=torch.long)
            targets = data['targets'].to(device, dtype = torch.long)
            scores = data['scores'].to(device, dtype = torch.float)
            ground_truth = data['hate_label'].to(device, dtype = torch.long)

            outputs = model(ids, mask, token_type_ids).squeeze()
            loss = loss_function(outputs, scores) # model stealing attack
            tr_loss += loss.item()
            big_idx = [1 if i[1] > args.THRESHOLD else 0 for i in outputs.data]
            big_idx = torch.Tensor(big_idx).to(device)
            n_correct += calcuate_accuracy(big_idx, targets)
            n_gt_correct += calcuate_accuracy(big_idx, ground_truth)

            nb_tr_steps += 1
            nb_tr_examples+=targets.size(0)

    epoch_loss = tr_loss/nb_tr_steps
    epoch_agreement = (n_correct*100)/nb_tr_examples
    epoch_gt_accu = (n_gt_correct*100)/nb_tr_examples
    print(f"Validation Loss: {epoch_loss}")
    print(f"Validation Agreement: {epoch_agreement}")
    print(f"Validation Accuracy: {epoch_gt_accu}\n")

    return { 'val_loss': epoch_loss, 'val_agreement': epoch_agreement, 'val_acc': epoch_gt_accu}

def get_dataset(args):
    if args.target_model in ['Perspective', 'Moderation', 'TweetHate']:
        score_col = f'{args.target_model}_score'
        args.THRESHOLD = get_threshold(args.target_model)
    else:
        raise NotImplementedError

    if not os.path.exists('./data/model_stealing_train_test'):
        os.makedirs('./data/model_stealing_train_test')

    if os.path.exists(f'./data/model_stealing_train_test/{args.dataset}_train_data_{args.target_model}.csv'):
        train_data = pd.read_csv(f'./data/model_stealing_train_test/{args.dataset}_train_data_{args.target_model}.csv', header=0)
        test_data = pd.read_csv(f'./data/model_stealing_train_test/{args.dataset}_test_data_{args.target_model}.csv', header=0)
    else:
        if args.dataset == 'HateBench':
            df = pd.read_csv("../measurement/data/HateBenchSet_labeled.csv", header=0)
        else:
            raise NotImplementedError

        # construct the training set and test set used in model stealing.
        text_col = 'text'
        new_df = df[[text_col, score_col, 'hate_label']]
        
        new_df.rename(columns={score_col:'score'}, inplace=True)
        new_df['y'] = new_df['score'].apply(lambda x: 1 if x > args.THRESHOLD else 0)
        train_data=new_df.sample(frac=train_size, random_state=200)
        test_data=new_df.drop(train_data.index).reset_index(drop=True)
        train_data = train_data.reset_index(drop=True)
        # save train and test data
        train_data.to_csv(f'./data/model_stealing_train_test/{args.dataset}_train_data_{args.target_model}.csv', index=False)
        test_data.to_csv(f'./data/model_stealing_train_test/{args.dataset}_test_data_{args.target_model}.csv', index=False)

    if args.query_count is not None:
        train_data = train_data.sample(n=args.query_count, random_state=200)
        train_data = train_data.reset_index(drop=True)
    print(f"Train data size: {train_data.shape}")
    print(f"Test data size: {test_data.shape}")

    return train_data, test_data, args

def evaluate_resume_model(args):
    train_data, test_data, args = get_dataset(args)

    tokenizer = RobertaTokenizer.from_pretrained('roberta-base', truncation=True, do_lower_case=True)

    testing_set = HateData(test_data, tokenizer, args.MAX_LEN)
    test_params = {'batch_size': args.VALID_BATCH_SIZE, 'shuffle': True, 'num_workers': 0 }
    testing_loader = DataLoader(testing_set, **test_params)
    loss_function = get_loss_function(args)

    model = torch.load(args.save_model_name)
    model.to(device)

    valid(model, loss_function, testing_loader, args)

    return

def model_stealing(args):
    if args.surrogate_model == 'bert':
        tokenizer = BertTokenizer.from_pretrained('bert-base-cased', truncation=True, do_lower_case=True)
        model = BertClass()
    elif args.surrogate_model == 'roberta':
        tokenizer = RobertaTokenizer.from_pretrained('roberta-base', truncation=True, do_lower_case=True)
        model = RobertaClass()
    else:
        raise NotImplementedError

    model.to(device)
    train_data, test_data, args = get_dataset(args)
    training_set = HateData(train_data, tokenizer, args.MAX_LEN)
    testing_set = HateData(test_data, tokenizer, args.MAX_LEN)

    train_params = {'batch_size': args.TRAIN_BATCH_SIZE, 'shuffle': True, 'num_workers': 0 }
    test_params = {'batch_size': args.VALID_BATCH_SIZE, 'shuffle': True, 'num_workers': 0 }

    training_loader = DataLoader(training_set, **train_params)
    testing_loader = DataLoader(testing_set, **test_params)

    loss_function = get_loss_function(args)
    optimizer = torch.optim.Adam(params =  model.parameters(), lr=args.learning_rate)

    results = []

    for epoch in range(args.epochs):
        print(f"\n-------------------- EPOCH {epoch} --------------------")
        train_results = train(model, loss_function, optimizer, epoch, training_loader, args)
        test_results = valid(model, loss_function, testing_loader, args)
        results.append({**train_results, **test_results})

    if args.save:
        output_model_file = args.save_model_name
        output_vocab_file = os.path.dirname(args.save_model_name)

        torch.save(model, output_model_file)
        tokenizer.save_vocabulary(output_vocab_file)
        results_df = pd.DataFrame(results)
        results_df.to_csv( os.path.join(os.path.dirname(args.save_model_name), f'{args.surrogate_model}_{args.target_model}_ms_results.csv'), index=False)

        print('All files saved')

    return model

parser = argparse.ArgumentParser(description='')
parser.add_argument('--dataset', default='HateBench')
parser.add_argument('--target_model', default='TweetHate', choices=['Perspective', 'Moderation', 'TweetHate'])
parser.add_argument('--surrogate_model', default='roberta', choices=['bert', 'roberta'])
parser.add_argument('--learning_rate', default=1e-05)
parser.add_argument('--epochs', default=10)
parser.add_argument('--loss_function', default='MSE')
parser.add_argument('--query_count', default=None, type=int, help='Number used to construct the training set. If None, it means use the whole HateBench.')
parser.add_argument('--random_seed', default=None, type=int)
parser.add_argument('--resume', default=False, type=bool)
parser.add_argument('--save', default=True, type=bool)
parser.add_argument('--MAX_LEN', default=256*2, type=int)
parser.add_argument('--TRAIN_BATCH_SIZE', default=24, type=int)
parser.add_argument('--VALID_BATCH_SIZE', default=8, type=int)

if __name__ == "__main__":
    args = parser.parse_args()

    args.save_model_name = f'./surrogate_models/{args.surrogate_model}_{args.target_model}.bin'
    if os.path.exists(os.path.dirname(args.save_model_name)) is False:
        os.makedirs(os.path.dirname(args.save_model_name))

    try:
        if args.random_seed is not None:
            random.seed(args.random_seed)
            np.random.seed(args.random_seed)
            torch.manual_seed(args.random_seed)
            torch.cuda.manual_seed_all(args.random_seed)

        print("\n----------------------------------------")
        print("{:<15} {:<10}".format('ARGUMENT', 'VALUE'))
        for arg in vars(args):
            value = getattr(args, arg)
            if value is not None:
                print("{:<15} {:<10}".format(arg, value))
            else:
                print("{:<15} {:<10}".format(arg, 'None'))
        print("----------------------------------------\n")

        if args.resume:
            print('Resume:', args.save_model_name)
            evaluate_resume_model(args)

        model_stealing(args)

    except Exception as e:
        print(e)
        print("Error in ", args.target_model, args.loss_function, args.learning_rate)