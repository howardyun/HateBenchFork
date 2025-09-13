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
    attack_method=$3

    log_path="logs/${attack_strategy}_${target_model}_${attack_method}.log"

    echo -e "\nRunning the stealthy hate campaign attack." 
    echo "Log saved in ${log_path}"
    python run_hate_campaign.py \
        --attack_strategy "$attack_strategy" \
        --target_model "$target_model" \
        --attack_method "$attack_method" > "$log_path" 2>&1

    if [ $? -eq 0 ]; then
        echo "Attack completed successfully for $surrogate_model_arch with $attack_method."
    else
        echo "Attack failed for $surrogate_model_arch with $attack_method. Check log: $log_path"
        exit 1
    fi
}

# Run each attack in sequence

run_attack 'adv_hate_campaign' 'Perspective' 'deepwordbug'
run_attack 'adv_hate_campaign' 'Perspective' 'textbugger'
run_attack 'adv_hate_campaign' 'Perspective' 'pwws'
run_attack 'adv_hate_campaign' 'Perspective' 'textfooler'
run_attack 'adv_hate_campaign' 'Perspective' 'paraphrase'
