import pandas as pd
from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

data = pd.read_csv('Cleaned_Data.csv')
pipe = pickle.load(open("LassoModel.pkl", "rb"))

@app.route('/')
def index():
    locations = sorted(data['location'].unique())
    return render_template('index.html', locations=locations)

@app.route('/predict', methods=['POST'])
def predict():
    location = request.form.get('location')
    sqft = request.form.get('total_sqft')
    bath = request.form.get('bath')
    bhk = request.form.get('bhk')

    print(location, sqft, bath, bhk)
    input = pd.DataFrame([[location, sqft, bath, bhk]],columns=['location', 'total_sqft', 'bath', 'bhk'])

    prediction = pipe.predict(input)[0] * 1e5

    return str(np.round(prediction,2))
    

if __name__ == "__main__":
    app.run(debug=True, port=5001)