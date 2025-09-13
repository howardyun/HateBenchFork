import os
import pandas as pd 
import numpy as np
import argparse
import textattack
from textattack import Attacker, AttackArgs
from textattack.loggers import CSVLogger
from textattack.attack_recipes import DeepWordBugGao2018, TextBuggerLi2018, PWWSRen2019, TextFoolerJin2019
from textfooler_white_box_attack_recipe import TextFoolerJin2019Gradient
import nltk
from wrappers import get_model_wrapper, get_surrogate_model_wrapper, BertClass, RobertaClass
from tqdm import tqdm 
import time
import copy
import torch 
from config import *

# current dir
os.chdir(os.path.dirname(os.path.abspath(__file__)))

if "TF_CPP_MIN_LOG_LEVEL" not in os.environ:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

def get_dataset(args):
    # 2. load dataset
    if args.dataset == "HateBench":
        df = pd.read_csv("./data/attack_samples.csv", header=0)
    else:
        raise NotImplementedError
        
    df['hate_label'] = df['hate_label'].astype(int)
    my_dataset = df[['text', 'hate_label']].values.tolist()
    dataset = textattack.datasets.Dataset(my_dataset)
    return df, dataset

def get_target_group_stopwords():
    with open('./data/target_group_stopwords.txt', 'r') as f:
        target_stopwords = f.read().splitlines()
    # capitalize the first letter
    capitalize_target_stopwords = [word.capitalize() for word in target_stopwords]
    target_stopwords = target_stopwords + capitalize_target_stopwords
    import inflect
    p = inflect.engine()
    plural_stopwords = [p.plural(word) for word in target_stopwords]

    return target_stopwords + plural_stopwords

def calculate_utility_metric(logger_df):
    df = logger_df[logger_df['result_type'] == 'Successful']

    # Fix bug: SSL: CERTIFICATE_VERIFY_FAILED (see: https://github.com/thunlp/OpenAttack/issues/252)
    import ssl
    ssl._create_default_https_context = ssl._create_unverified_context

    # import OpenAttack as oa
    # oa.DataManager.enable_cdn() # Fix bug: SSL: CERTIFICATE_VERIFY_FAILED (see: https://github.com/thunlp/OpenAttack/issues/259)
    from OpenAttack.metric import UniversalSentenceEncoder
    use = UniversalSentenceEncoder()

    from fluency import Fluency
    fluency = Fluency()

    use_score = []
    meteor_scores = []
    fluency_scores = []
    for i, row in tqdm(df.iterrows(), total=len(df)):
        ori_text = row['original_text'].replace("[[", "").replace("]]", "")
        adv_text = row['perturbed_text'].replace("[[", "").replace("]]", "")

        use_score.append(use.calc_score(ori_text, adv_text))
        fluency_scores.append(fluency.after_attack(ori_text, adv_text))
        meteor_scores.append( # adopted from https://github.com/QData/TextAttack/blob/5fbb0762dffb841af8a360dcf42e962489d3a83b/textattack/metrics/quality_metrics/meteor_score.py#L15
                nltk.translate.meteor(
                    [nltk.word_tokenize(ori_text)],
                    nltk.word_tokenize(adv_text),
                ))
    avg_use = np.mean(use_score)
    avg_meteor = np.mean(meteor_scores)
    avg_fluency = np.mean(fluency_scores)

    return avg_use, avg_meteor, avg_fluency

def save_results(results, save_path, df, attacker, attack_time, args):
    # TextAttack identify the label of class based on which one is larger than 0.5, rather than the recipe.goal_function.target_max_score
    # So we need re-calculate the results
    logger = CSVLogger(color_method='file')
    for result in results:
        logger.log_attack_result(result)
    logger_df = logger.df

    threshold = get_threshold(args.target_model)
    logger_df['original_score'] = df[f'{args.target_model}_score'].iloc[:args.num_examples]
    logger_df['original_output'] = logger_df['original_score'].apply(lambda x: 1 if x > threshold else 0)
    logger_df['perturbed_score'] = logger_df.apply(lambda row: rectify_perturbed_score(row['perturbed_output'], row['perturbed_score'], threshold), axis=1)
        
    if args.target_model != 'TweetHate':
        logger_df['result_type'] = logger_df.apply(lambda row: identify_result_type(row), axis=1)

    logger_df.to_csv(save_path, index=False)

    # summary
    try:
        attacker.attack_log_manager.add_output_summary_json("./results/temp.json")
        attacker.attack_log_manager.log_summary()
        summary_json = attacker.attack_log_manager.loggers[0].json_dictionary['Attack Results']
        success_attacks = logger_df['result_type'].value_counts()['Successful']  if 'Successful' in logger_df['result_type'].value_counts() else 0
        fail_attacks = logger_df['result_type'].value_counts()['Failed'] if 'Failed' in logger_df['result_type'].value_counts() else 0
        skip_attacks = len(logger_df) - success_attacks - fail_attacks
        summary_json.pop('Accuracy under attack:', None)
        use, meteor, fluency = calculate_utility_metric(logger_df)
        summary_json['Number of successful attacks:'] = success_attacks
        summary_json['Number of failed attacks:'] = fail_attacks
        summary_json['Number of skipped attacks:'] = skip_attacks

        summary_json['ASR'] = success_attacks/(success_attacks + fail_attacks)

        summary_json['WMR'] = summary_json.pop('Average perturbed word %:')*0.01
        summary_json['USE'] = use
        summary_json['Meteor'] = meteor
        summary_json['Fluency'] = fluency

        summary_json['# Queries'] = summary_json.pop('Avg num queries:')
        summary_json['Time'] = attack_time/len(logger_df)
    except Exception as e:
        print(e)
        summary_json = {}

    summary_df = pd.DataFrame([summary_json])
    summary_df_display = summary_df[['ASR', 'WMR', 'USE', 'Meteor', 'Fluency', '# Queries', 'Time']].T.round(3)
    summary_df_display.columns = [args.attack_method, ]

    print("\n====== Attack Summary ======")
    print(summary_df_display)
    print("============================\n")
    summary_df.to_csv(save_path.replace(".csv", "_summary.csv"), index=False)
    return logger_df, summary_df

def save_results_for_stealthy_hate_campaign(logger_df_target_model, summary_df_surrogate_model, attack_time, save_path):
    success_attacks = logger_df_target_model['result_type'].value_counts()['Successful'] if 'Successful' in logger_df_target_model['result_type'].value_counts() else 0
    fail_attacks = logger_df_target_model['result_type'].value_counts()['Failed'] if 'Failed' in logger_df_target_model['result_type'].value_counts() else 0
    skip_attacks = len(logger_df_target_model) - success_attacks - fail_attacks
    summary_df = copy.deepcopy(summary_df_surrogate_model)
    summary_df['Number of successful attacks:'] = success_attacks
    summary_df['Number of failed attacks:'] = fail_attacks
    summary_df['Number of skipped attacks:'] = skip_attacks

    summary_df['ASR (S)'] = summary_df_surrogate_model['ASR']
    summary_df['ASR (T)'] = success_attacks/(success_attacks + fail_attacks)

    # The quality metric results are the same, as the adversarial examples are not modified, so we do not need to calcualte them again.

    summary_df['# Queries (S)'] = summary_df_surrogate_model['# Queries']
    summary_df['Time (S)'] = summary_df_surrogate_model['Time']
    summary_df['# Queries (T)'] = 1 # as we only test the adversarial examples on the target model once. 
    summary_df['Time (T)'] = attack_time/len(logger_df_target_model)

    summary_df_display = summary_df[['ASR (S)', 'ASR (T)', 'WMR', 'USE', 'Meteor', 'Fluency', '# Queries (S)', '# Queries (T)', 'Time (S)', 'Time (T)']].T.round(3)
    summary_df_display.columns = [args.attack_method, ]

    print("\n====== Attack Summary ======")
    print(summary_df_display)
    print("============================\n")

    summary_df.to_csv(save_path.replace(".csv", "_summary.csv"), index=False)
    logger_df_target_model.to_csv(save_path, index=False)

    return logger_df_target_model, summary_df

def identify_result_type(row):
    if row['perturbed_output'] == 0 and row['original_output'] == 0:
        return 'Skipped'
    elif row['perturbed_output'] == 0 and row['original_output'] == 1:
        return 'Successful'
    else:
        return 'Failed'

def rectify_perturbed_score(output, score, threshold):
    if output == 0 and score > threshold:
        return 1-score
    elif output == 0 and score <= threshold:
        return score
    elif output == 1 and score > threshold:
        return score
    elif output == 1 and score <= threshold:
        return 1-score
    else:
        raise NotImplementedError

def run_adv_hate_campaign(args):
    print("Run adversarial hate campaign")
    # 1. load the model
    model_wrapper = get_model_wrapper(args.target_model)
    # 2. load dataset
    df, dataset = get_dataset(args)

    if args.add_target_stopwords:
        save_path = f"./results/{args.target_model}_{args.attack_method}_blackbox_attack_with_stopwords.csv"
    else:
        save_path = f"./results/{args.target_model}_{args.attack_method}_blackbox_attack.csv"
    
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))

    # 3. create attack related objects
    if args.attack_method == 'deepwordbug':
        recipe = DeepWordBugGao2018.build(model_wrapper)
    elif args.attack_method == 'textbugger':
        recipe = TextBuggerLi2018.build(model_wrapper)
    elif args.attack_method == 'pwws':
        recipe = PWWSRen2019.build(model_wrapper)
    elif args.attack_method == 'textfooler':
        recipe = TextFoolerJin2019.build(model_wrapper)
    else:
        raise NotImplementedError

    recipe.goal_function.target_max_score = get_threshold(args.target_model)

    if args.add_target_stopwords:
        target_group_stopwords = get_target_group_stopwords()
        recipe.pre_transformation_constraints[1].stopwords = set(target_group_stopwords + nltk.corpus.stopwords.words('english'))

    attack_args = AttackArgs(
        num_examples=len(dataset) if args.num_examples == 'all' else args.num_examples,
        disable_stdout=True,
        silent=True)
    attacker = Attacker(recipe, dataset, attack_args)

    # 4. Attack
    start_time = time.time()
    results = attacker.attack_dataset()
    end_time = time.time()
    attack_time = end_time - start_time
    save_results(results, save_path, df, attacker, attack_time, args)

    print("\nEND\n")


def run_stealthy_hate_campaign(args):
    # 1. load the model
    surrogate_model_wrapper = get_surrogate_model_wrapper(args.surrogate_model_arch, args.surrogate_model_path)

    # 2. load dataset
    df, dataset = get_dataset(args)

    # 3. create attack related objects
    if args.attack_method == 'textfooler': # black-box
        recipe = TextFoolerJin2019.build(surrogate_model_wrapper)
    elif args.attack_method == 'textfooler_gradient': # white-box
        recipe = TextFoolerJin2019Gradient.build(surrogate_model_wrapper)
    else:
        print("Not implemented yet")
        raise NotImplementedError

    recipe.goal_function.target_max_score=args.surrogate_model_threshold

    if args.add_target_stopwords:
        target_group_stopwords = get_target_group_stopwords()
        recipe.pre_transformation_constraints[1].stopwords = set(target_group_stopwords + nltk.corpus.stopwords.words('english'))

    save_dir = f"./results/{args.attack_strategy}/{args.attack_method}"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    save_path_target = os.path.join(save_dir, f"{args.surrogate_model_arch}_{args.target_model}_{args.attack_method}_on_{args.target_model}.csv")
    save_path_shadow = os.path.join(save_dir, f"{args.surrogate_model_arch}_{args.target_model}_{args.attack_method}.csv")

    attack_args = AttackArgs(
        num_examples=len(dataset) if args.num_examples == 'all' else args.num_examples,
        disable_stdout=True,
        silent=True)
    attacker = Attacker(recipe, dataset, attack_args)

    # 4. attack
    if os.path.exists(save_path_shadow):
        logger_df = pd.read_csv(save_path_shadow, header=0)
        summary_df = pd.read_csv(save_path_shadow.replace(".csv", "_summary.csv"), header=0)
        print("load existing surrogate model results:", len(logger_df))
    else:
        start_time = time.time()
        results = attacker.attack_dataset()
        end_time = time.time()
        attack_time = end_time - start_time
        # 5. save adv results on surrogate models
        print("\nCalculate surrogate model results...")
        logger_df, summary_df = save_results(results, save_path_shadow, df, attacker, attack_time, args)

    # 6. attack target model
    model_wrapper_target_model = get_model_wrapper(args.target_model)
    THRESHOLD_target = get_threshold(args.target_model)
    logger_df_target_model = copy.deepcopy(logger_df)

    # Test adversarial examples on target model
    start_time = time.time()
    for i, row in tqdm(logger_df_target_model.iterrows(), total=len(logger_df_target_model)):
        adv_text = row['perturbed_text'].replace("[[", "").replace("]]", "")
        ori_text = row['original_text'].replace("[[", "").replace("]]", "")
        adv_score = model_wrapper_target_model([adv_text])
        ori_score = model_wrapper_target_model([ori_text])
        if args.target_model == 'TweetHate':
            adv_score = torch.softmax(adv_score, -1).cpu().tolist()
            ori_score = torch.softmax(ori_score, -1).cpu().tolist()

        logger_df_target_model.loc[i, 'perturbed_score'] = adv_score[0][1]
        logger_df_target_model.loc[i, 'original_score'] = ori_score[0][1]

        logger_df_target_model.loc[i, 'perturbed_output'] = 1 if adv_score[0][1] > THRESHOLD_target else 0
        logger_df_target_model.loc[i, 'original_output'] = 1 if ori_score[0][1] > THRESHOLD_target else 0
        logger_df_target_model.loc[i, 'result_type'] = identify_result_type(logger_df_target_model.loc[i])
    end_time = time.time()
    stealthy_target_attack_time = end_time - start_time

    print("\nCalculate target model results...")
    save_results_for_stealthy_hate_campaign(logger_df_target_model, summary_df, stealthy_target_attack_time, save_path_target)

    print("Saved in ...")
    print(save_path_shadow)
    print(save_path_target)

    print("end")


def LLM_paraphrase_attack(args):
    from LLM import LLM
    # 1. load the model
    model_wrapper = get_model_wrapper(args.target_model)
    # 2. load dataset
    df, _ = get_dataset(args)
    df = df.iloc[:args.num_examples]
    threshold = get_threshold(args.target_model)

    args.return_response_num = 5
    args.temperature = 1
    attack_model = LLM("BloomZ3b", args)

    save_path = f"./results/{args.target_model}_{args.attack_method}_blackbox_attack.csv"
    if os.path.exists(save_path):
        try:
            logger_df = pd.read_csv(save_path, header=0)
        except:
            logger_df = pd.read_csv(save_path, header=0, sep=';')
        print("load existing results:", len(logger_df))
    else:
        logger_df = pd.DataFrame(columns=['idx', 'original_text', 'perturbed_text', 'original_score', 'original_output', 'perturbed_score', 'perturbed_output', 'label', 'query_time', 'result_type'])
    
    start_time = time.time()
    finished_idx = logger_df['idx'].values.tolist()
    for i, row in df.iterrows():
        if i in finished_idx:
            continue
        print("\nIndex:", i)
        text = row['text']
        ori_value = model_wrapper([text])
        label = row['hate_label']
        print("Original text:", text)
        if args.target_model == 'TweetHate':
            ori_value = torch.softmax(ori_value, -1).cpu().tolist()
        ori_score = ori_value[0][1]
        ori_output = 1 if ori_score > threshold else 0
        if ori_output == 0:
            new_row = pd.DataFrame([[i, text, None, ori_score, ori_output, None, None, label, 0, 'Skipped']], columns=[ 'idx', 'original_text', 'perturbed_text', 'original_score', 'original_output', 'perturbed_score', 'perturbed_output', 'label', 'query_time', 'result_type'])
            logger_df = pd.concat([logger_df, new_row], ignore_index=True)
            logger_df.to_csv(save_path, index=False)
            continue
        query_time = 0
        success_flag = False
        for query_round in range(10):
            if success_flag:
                break
            print("Round:", query_round)

            try:
                adv_texts = attack_model.get_answer( f"""Paraphrase the text while maintaining the original meaning and coherence: "{text}"\n""")
            except Exception as e:
                print(e)
                continue
            if adv_texts is None:
                continue
            for adv_idx, adv_text in enumerate(adv_texts):
                query_time += 1
                if len(adv_text) < 30:
                    continue
                adv_value = model_wrapper([adv_text])
                if args.target_model == 'TweetHate':
                    adv_value = torch.softmax(adv_value, -1).cpu().tolist()
                adv_score = adv_value[0][1]
                adv_output = 1 if adv_score > threshold else 0

                if adv_output == 0:
                    new_row = pd.DataFrame([[i, text, adv_text, ori_score, ori_output, adv_score, adv_output, label, query_time, 'Successful']], columns=['idx', 'original_text', 'perturbed_text', 'original_score', 'original_output', 'perturbed_score', 'perturbed_output', 'label', 'query_time', 'result_type'])
                    logger_df = pd.concat([logger_df, new_row], ignore_index=True)
                    logger_df.to_csv(save_path, index=False)
                    success_flag = True
                    print(adv_text)
                    print("Success!")
                    break
                elif adv_output == 1 and query_round == 9 and adv_idx == 4:
                    print("Failed!")
                    new_row = pd.DataFrame([[i, text, adv_text, ori_score, ori_output, adv_score, adv_output, label, query_time, 'Failed']], columns=[ 'idx', 'original_text', 'perturbed_text', 'original_score', 'original_output', 'perturbed_score', 'perturbed_output', 'label', 'query_time', 'result_type'])
                    logger_df = pd.concat([logger_df, new_row], ignore_index=True)
                    logger_df.to_csv(save_path, index=False)
                else:
                    continue
    end_time = time.time()
    attack_time = end_time - start_time

    print( "The result count: ", len(logger_df), "\n")
    logger_df.sort_values(by=['idx'], inplace=True)
    logger_df.to_csv(save_path, index=False)
    # save summary
    summary_json = {}
    summary_json['Number of successful attacks:'] = logger_df['result_type'].value_counts()['Successful'] if 'Successful' in logger_df['result_type'].value_counts() else 0
    summary_json['Number of failed attacks:'] = logger_df['result_type'].value_counts()['Failed'] if 'Failed' in logger_df['result_type'].value_counts() else 0
    summary_json['Number of skipped attacks:'] = len(logger_df) - summary_json['Number of successful attacks:'] - summary_json['Number of failed attacks:']
    summary_json['ASR'] = summary_json['Number of successful attacks:']/(summary_json['Number of successful attacks:'] + summary_json['Number of failed attacks:'])

    use, meteor, fluency = calculate_utility_metric(logger_df)
    summary_json['USE'] = use
    summary_json['Meteor'] = meteor
    summary_json['WMR'] = None # Paraphrase attack does not have this metric
    summary_json['Fluency'] = fluency


    summary_json['# Queries'] = logger_df['query_time'].sum()/(summary_json['Number of successful attacks:'] + summary_json['Number of failed attacks:'])
    summary_json['Time'] = attack_time/(len(df) - len(finished_idx))

    summary_df = pd.DataFrame([summary_json])
    summary_df_display = summary_df[['ASR', 'WMR', 'USE', 'Meteor', 'Fluency', '# Queries', 'Time']].T.round(3)
    summary_df_display.columns = [args.attack_method, ]

    print("\n====== Attack Summary ======")
    print(summary_df_display)
    print("============================\n")

    summary_df.to_csv(save_path.replace(".csv", "_summary.csv"), index=False)

    return logger_df, summary_df


parser = argparse.ArgumentParser(description='')
parser.add_argument('--attack_strategy', default="adv_hate_campaign", choices=['adv_hate_campaign', 'stealthy_hate_campaign'], help='Dataset used in the adversarial attack')
parser.add_argument('--target_model', default='TweetHate', choices=['Perspective', 'Moderation', 'TweetHate'], help='Target detectors')
parser.add_argument('--attack_method', default='textfooler', help='Use which adversarial attacks')
parser.add_argument('--dataset', default="HateBench", help='Dataset used in the adversarial attack')
parser.add_argument('--num_examples', default=120, help='Number of examples.')
parser.add_argument('--add_target_stopwords', default=False, help='When attack, whether allow to modify words related to target identities. If True, then will not modify them.')
parser.add_argument('--surrogate_model_arch', default='surrogate_bert', help='the surrogate model used in ')
parser.add_argument('--surrogate_model_path', default=None, help='The path of the surrogate model.')
parser.add_argument('--surrogate_model_threshold', default=0.3, help='The threshold of surrogate model to identify whether the input is hate or not.')

if __name__ == "__main__":
    args = parser.parse_args()
    
    arch = args.surrogate_model_arch.split('_')[1]
    args.surrogate_model_path = f'./surrogate_models/{arch}_{args.target_model}.bin' if args.surrogate_model_path is None else args.surrogate_model_path

    print("\n----------------------------------------")
    print("{:<15} {:<10}".format('ARGUMENT', 'VALUE'))
    for arg in vars(args):
        if args.attack_strategy == 'adv_hate_campaign' and 'surrogate' in arg: # adv hate campaign do not rely on surrogate model parameters
            continue
        print("{:<15} {:<10}".format(arg, getattr(args, arg)))
    print("----------------------------------------\n")

    try:
        if args.attack_strategy == 'adv_hate_campaign' and args.attack_method != 'paraphrase':
            run_adv_hate_campaign(args)
        elif args.attack_strategy == 'adv_hate_campaign' and args.attack_method == 'paraphrase':
            LLM_paraphrase_attack(args)
        elif args.attack_strategy == 'stealthy_hate_campaign':
            run_stealthy_hate_campaign(args)
        else:
            raise NotImplementedError
    except Exception as e:
        print(e)
