import streamlit as st
import numpy as np
import pickle 
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

## load the model 
model = load_model('LSTM-model.h5')

##load the tokenizer
with open("tokenizer.pickle", "rb") as handle:
    tokenizer = pickle.load(handle)

## Function to predict the word
def predict_next_word(model, tokenizer, text, max_length=14):
    
    # Tokenize and pad the input text
    input_sequence = tokenizer.texts_to_sequences([text])
    if len(input_sequence) > max_length:
        input_sequence = input_sequence[-max_length:]
    input_sequence = pad_sequences(input_sequence, maxlen=max_length, padding='pre')

    # Predict the next word
    predicted = model.predict(input_sequence)
    predicted_word = tokenizer.index_word[np.argmax(predicted)]

    return predicted_word

### Streamlit APP

st.title("Next Word Prediction using LSTM")
input_text = st.text_input("Enter your text here:", "Default Word")
if st.button("Predict Next Word"):
    next_word = predict_next_word(model, tokenizer, input_text)
    st.write("Predicted Word🪄:", next_word)
