import transformers
import detoxify
import textattack
from textattack.models.wrappers import HuggingFaceModelWrapper
import pandas as pd
import numpy as np
import OpenAttack
import nltk


# Download necessary NLTK data
nltk.download('averaged_perceptron_tagger_eng')

# Test 1: Load a transformers model
try:
    tokenizer = transformers.AutoTokenizer.from_pretrained("cardiffnlp/twitter-roberta-base-hate-latest")
    model = transformers.AutoModelForSequenceClassification.from_pretrained("cardiffnlp/twitter-roberta-base-hate-latest")
    print("✅ Transformers loaded successfully!")
except Exception as e:
    print(f"❌ Transformers failed: {e}")

# Test 2: Detoxify Model
try:
    detoxify_model = detoxify.Detoxify('original')
    score = detoxify_model.predict("This is a test sentence.")
    print(f"✅ Detoxify works! Output: {score}")
except Exception as e:
    print(f"❌ Detoxify failed: {e}")

# Test 3: TextAttack
try:
    model_wrapper = HuggingFaceModelWrapper(model, tokenizer)
    attack = textattack.attack_recipes.TextFoolerJin2019.build(model_wrapper)
    print("✅ TextAttack module initialized successfully!")
except Exception as e:
    print(f"❌ TextAttack failed: {e}")

# Test 4: OpenAttack
try:
    OpenAttack.DataManager.enable_cdn()
    oa_model = OpenAttack.attackers.TextBuggerAttacker()
    print("✅ OpenAttack loaded successfully!")
except Exception as e:
    print(f"❌ OpenAttack failed: {e}")

# Test 6: Check Pandas & NumPy
try:
    df = pd.DataFrame(np.random.rand(5, 3), columns=["A", "B", "C"])
    print(f"✅ Pandas & NumPy work!")
except Exception as e:
    print(f"❌ Pandas/NumPy test failed: {e}")

print("🔍 Basic test completed!")