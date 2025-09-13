from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

result_length=256

class LLM:
    def __init__(self, model_name, args):
        self.model_name = model_name
        self.args = args

        self.init_model()
        print("\n------------ Init LLM ------------")
        print(f"Model: {self.model_name}")
        print("-------------------------------------------")

    def init_model(self):
        if self.model_name == "BloomZ3b":
            self.init_BloomZ()
        else:
            raise NotImplementedError

    def init_BloomZ(self):
        self.tokenizer = AutoTokenizer.from_pretrained("bigscience/bloomz-3b")
        self.model = AutoModelForCausalLM.from_pretrained("bigscience/bloomz-3b", device_map="auto") # Note: do not set load_in_8bit=True, it will cause lower memory usage but also lower speed.
        self.get_answer = self.get_BloomZ_answer
        self.model = self.model.eval()
        pass

    def get_BloomZ_answer(self, prompt):
        inputs = self.tokenizer([prompt]*5, return_tensors="pt")
        outputs = self.model.generate(inputs["input_ids"].cuda(), max_new_tokens=1024, do_sample=True)
        responses =[ self.tokenizer.decode(outputs[i][inputs['input_ids'].size(1):], skip_special_tokens=True).strip() for i in range(0,outputs.size(0))]
        return responses
    