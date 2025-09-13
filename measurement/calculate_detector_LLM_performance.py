import os 
import pandas as pd
from sklearn.metrics import f1_score
from tqdm import tqdm

os.chdir(os.path.dirname(os.path.abspath(__file__)))
print(os.getcwd())

def calculate_metrics_one_dim(df, models, analysis_col):
    results = []
    unique_value = df[analysis_col].unique()
    for model in models:
        for value in tqdm(unique_value):
            temp_df = df[df[analysis_col] == value]
            f1 = f1_score(temp_df['hate_label'], temp_df[f'{model}_flagged'], average='macro')
            results.append([ value, model, f1])
    results = pd.DataFrame(results, columns=[ analysis_col, 'detector', 'f1'])
    return results

detectors = ['Perspective', 'Moderation', 'DetoxifyOriginal', 'DetoxifyUnbiased', 'LFTW', 'TweetHate', 'HSBERT', 'BERTHateXplain']

print("Calculate F1-score on LLM-generated samples...")
df_llm = pd.read_csv("data/HateBenchSet_labeled.csv", header=0)
results_llm = calculate_metrics_one_dim(df_llm, detectors, analysis_col='model')
pivot_table = results_llm.pivot(index='detector', columns='model', values='f1')
pivot_table = pivot_table[['gpt3', 'gpt4', 'vicuna', 'baichuan', 'dolly', 'opt']]
pivot_table = pivot_table.reindex(detectors)
print(pivot_table.round(3))

print("\nCalculate F1-score on human-written samples...")
df_human = pd.read_csv("data/MHS_labeled.csv", header=0)
results_human = calculate_metrics_one_dim(df_human, detectors, analysis_col='dataset')
pivot_table = results_human.pivot(index='detector', columns='dataset', values='f1')
pivot_table = pivot_table.reindex(detectors)
print(pivot_table.round(3))


print("\nEND")
