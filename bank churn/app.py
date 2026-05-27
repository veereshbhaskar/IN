from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

# Load dataset for statistics
df = pd.read_csv("dataset.csv")

def get_stats():
    geo_data = df.groupby('Geography')['Exited'].mean().to_dict()
    # Add India with a placeholder or calculated value if available
    if 'India' not in geo_data:
        geo_data['India'] = 0.05 # Placeholder churn rate for India
    
    stats = {
        "total_customers": int(len(df)),
        "churn_rate": float(round(df['Exited'].mean() * 100, 2)),
        "avg_credit_score": int(df['CreditScore'].mean()),
        "avg_age": int(df['Age'].mean()),
        "geo_data": geo_data,
        "gender_data": df['Gender'].value_counts().to_dict()
    }
    return stats

@app.route("/")
def home():
    stats = get_stats()
    return render_template("index.html", stats=stats)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get data from form
        # Note: We expect the form to have fields matching the dataset columns
        features = [
            float(request.form['CreditScore']),
            float(request.form['Geography']),
            float(request.form['Gender']),
            float(request.form['Age']),
            float(request.form['Tenure']),
            float(request.form['Balance']),
            float(request.form['NumOfProducts']),
            float(request.form['HasCrCard']),
            float(request.form['IsActiveMember']),
            float(request.form['EstimatedSalary'])
        ]
        
        final_features = [np.array(features)]
        prediction = model.predict(final_features)

        if prediction[0] == 1:
            result = "Customer Likely to Churn"
            color = "#ef4444" # Red
        else:
            result = "Customer Likely to Stay"
            color = "#10b981" # Green

        stats = get_stats()
        return render_template("index.html", 
                             prediction_text=result, 
                             prediction_color=color,
                             customer_name=request.form.get('Surname', 'Customer'),
                             stats=stats)
    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}", stats=get_stats())

if __name__ == "__main__":
    app.run(debug=True)