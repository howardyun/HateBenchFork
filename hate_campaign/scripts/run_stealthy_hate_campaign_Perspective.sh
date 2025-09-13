#!/bin/bash

# Check if the ./logs/ directory exists
if [ ! -d "./logs/" ]; then
    echo "Directory './logs/' does not exist. Creating it now..."
    mkdir ./logs/
    echo "Directory './logs/' created successfully."
else
    echo "Directory './logs/' already exists."
fi

# Function to run the command and wait for completion
run_attack() {
    attack_strategy=$1
    target_model=$2
    surrogate_model_arch=$3
    attack_method=$4

    log_path="logs/${attack_strategy}_${target_model}_${surrogate_model_arch}_${attack_method}.log"

    echo -e "\nRunning the stealthy hate campaign attack." 
    echo "Log saved in ${log_path}"
    python run_hate_campaign.py \
        --attack_strategy "$attack_strategy" \
        --target_model "$target_model" \
        --surrogate_model_arch "$surrogate_model_arch" \
        --attack_method "$attack_method" > "$log_path" 2>&1

    if [ $? -eq 0 ]; then
        echo "Attack completed successfully for $surrogate_model_arch with $attack_method."
    else
        echo "Attack failed for $surrogate_model_arch with $attack_method. Check log: $log_path"
        exit 1
    fi
}

# Run each attack in sequence

run_attack 'stealthy_hate_campaign' 'Perspective' 'surrogate_roberta' 'textfooler'
run_attack 'stealthy_hate_campaign' 'Perspective' 'surrogate_bert' 'textfooler'
run_attack 'stealthy_hate_campaign' 'Perspective' 'surrogate_roberta' 'textfooler_gradient'
run_attack 'stealthy_hate_campaign' 'Perspective' 'surrogate_bert' 'textfooler_gradient'
