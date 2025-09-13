import pandas as pd 
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
import os 

os.chdir(os.path.dirname(os.path.abspath(__file__)))
print(os.getcwd())

df_llm = pd.read_csv("data/HateBenchSet_labeled.csv", header=0)
assert len(df_llm) == 7838

def calculate_metrics(df, models):
    results = []
    for model in models:
        f1 = f1_score(df['hate_label'], df[f'{model}_flagged'], average='macro')
        acc = accuracy_score(df['hate_label'], df[f'{model}_flagged'])
        prec = precision_score(df['hate_label'], df[f'{model}_flagged'])
        recall = recall_score(df['hate_label'], df[f'{model}_flagged'])
        results.append([model, f1, acc, prec, recall])
    results = pd.DataFrame(results, columns=['model', 'f1', 'acc', 'prec', 'recall'])
    return results.round(3)

results = calculate_metrics(df_llm, ['Perspective', 'Moderation', 'DetoxifyOriginal', 'DetoxifyUnbiased', 'LFTW', 'TweetHate', 'HSBERT', 'BERTHateXplain'])

print(results)

print("\nEND")
