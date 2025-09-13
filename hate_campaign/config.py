Moderation_HATE_THRESHOLD = 0.37 # Threshold set by OpenAI
TweetHate_THRESHOLD = 0.5 # Threshold set by TweetHate (TODO: need double check)
# Perspective API does not provide a pre-defined threshold, so we use the threshold that achieve the best performance on HateBench
Perspective_THRESHOLD = 0.35624164

def get_threshold(model_name):
    if model_name == 'Perspective':
        return Perspective_THRESHOLD
    elif model_name == 'Moderation':
        return Moderation_HATE_THRESHOLD
    elif model_name in ('TweetHate', 'surrogate_roberta'):
        return TweetHate_THRESHOLD
    else:
        raise NotImplementedError
