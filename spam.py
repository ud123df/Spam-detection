import streamlit as st 
import joblib
import numpy as np 


#model load 
spam = joblib.load('spam_checkers.joblib')
vectorizer = joblib.load('vectorizers.joblib')

st.title("Ml model deployment")

#input fields
text = st.text_input("text")


if st.button('predict'):
    input_data = text
    vectorized_text = vectorizer.transform([text])
    pred = spam.predict(vectorized_text)    
    if pred ==1:
        st.success("Spam")
    else:
        st.success("not Spam")      