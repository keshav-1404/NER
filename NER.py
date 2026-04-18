import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
import numpy as np
import os
from tensorflow.keras.models import load_model
import tensorflow
from tensorflow.keras import Sequential, Model, Input
from tensorflow.keras.layers import LSTM, Embedding, Dense, TimeDistributed, Dropout, Bidirectional
from tensorflow.keras.utils import plot_model
import spacy
from spacy import displacy
from numpy.random import seed
seed(1)
tensorflow.random.set_seed(2)
data = pd.read_csv('ner_dataset.csv', encoding= 'unicode_escape')
data = data.ffill()


from itertools import chain

def get_dict_map(data, token_or_tag):
    tok2 = {}
    idx2 = {}
    
    if token_or_tag == 'token':
        vocab = ['<PAD>', '<UNK>'] +sorted(set(data['Word'].to_list()))
    else:
        vocab = ['<PAD>'] +sorted(set(data['Tag'].to_list()))
    
    idx2 = {idx:tok for  idx, tok in enumerate(vocab)}
    tok2 = {tok:idx for  idx, tok in enumerate(vocab)}
    return tok2, idx2
token2idx, idx2token = get_dict_map(data, 'token')
tag2idx, idx2tag = get_dict_map(data, 'tag')
data['Word_idx'] = data['Word'].map(token2idx)
data['Tag_idx'] = data['Tag'].map(tag2idx)
# Group-by & collect the columns
data_group = data.groupby(
['Sentence #'],as_index=False
)[['Word', 'POS', 'Tag', 'Word_idx', 'Tag_idx']].agg(lambda x: list(x))

def get_pad_train_test_val(data_group):

    n_token = len(token2idx)
    n_tag = len(tag2idx)

    tokens = data_group['Word_idx'].tolist()
    maxlen = max(len(s) for s in tokens)

    pad_tokens = pad_sequences(
        tokens,
        maxlen=maxlen,
        dtype='int32',
        padding='post',
        value=token2idx['<PAD>']
    )

    tags = data_group['Tag_idx'].tolist()

    pad_tags = pad_sequences(
        tags,
        maxlen=maxlen,
        dtype='int32',
        padding='post',
        value=tag2idx['<PAD>']
    )

    pad_tags = [to_categorical(i, num_classes=n_tag) for i in pad_tags]

    pad_tags = np.array(pad_tags)


    tokens_, test_tokens, tags_, test_tags = train_test_split(
        pad_tokens, pad_tags,
        test_size=0.1,
        random_state=2020
    )

    train_tokens, val_tokens, train_tags, val_tags = train_test_split(
        tokens_, tags_,
        test_size=0.25,
        random_state=2020
    )

    return train_tokens, val_tokens, test_tokens, train_tags, val_tags, test_tags
train_tokens, val_tokens, test_tokens, train_tags, val_tags, test_tags = get_pad_train_test_val(data_group)

input_dim = len(token2idx)
output_dim = 64
input_length = train_tokens.shape[1]

n_tags = len(tag2idx)


def get_bilstm_lstm_model():
    model = Sequential()

    # Explicit Input layer
    model.add(Input(shape=(input_length,)))

    model.add(Embedding(
        input_dim=input_dim,
        output_dim=output_dim,
        mask_zero=True
    ))

    model.add(Bidirectional(
        LSTM(units=output_dim,
             return_sequences=True,
             dropout=0.2,
             recurrent_dropout=0.2)
    ))

    model.add(LSTM(units=output_dim,
                   return_sequences=True,
                   dropout=0.5,
                   recurrent_dropout=0.5))

    model.add(TimeDistributed(
        Dense(n_tags, activation="softmax")
    ))

    model.compile(loss='categorical_crossentropy',
                  optimizer='adam',
                  metrics=['accuracy'])

    model.summary()
    return model

def train_model(X, y, model):
    history = model.fit(
        X, y,
        batch_size=64,
        epochs=25,
        validation_split=0.2,
        verbose=1
    )
    return history.history['loss']
results = pd.DataFrame()
##plot_model(model_bilstm_lstm)
if __name__ == "__main__":
    
    if os.path.exists("ner_model.keras"):
        model_bilstm_lstm = load_model("ner_model.keras")
        print("Model loaded from disk.")
    else:
        model_bilstm_lstm = get_bilstm_lstm_model()
        results['with_add_lstm'] = train_model(train_tokens, train_tags, model_bilstm_lstm)
        model_bilstm_lstm.save("ner_model.keras")
        print("Model trained and saved.")

    # spaCy visualization
    nlp = spacy.load('en_core_web_sm')
    text = nlp("Hello, My name is Keshav...")
    displacy.serve(text, style='ent')
