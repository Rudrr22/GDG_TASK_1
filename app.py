from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model
with open('Gradient_gdg.pkl', 'rb') as f:
    model = pickle.load(f)

@app.route('/', methods=['GET', 'POST'])
def predict():
    prediction = None
    error = None

    if request.method == 'POST':
        try:
            # Form field names should match the input names in index.html
            inputs = [
                float(request.form['site_area']),
                float(request.form['water_consumption']),
                float(request.form['recycling_rate']),
                float(request.form['utilisation_rate']),
                float(request.form['air_quality_index']),
                float(request.form['issue_resolution_time']),
                float(request.form['resident_count']),
                float(request.form['structure_type_encoded'])
            ]

            prediction = model.predict([inputs])[0]

        except ValueError:
            error = "Please enter valid numeric values in all fields."
        except Exception as e:
            error = f"Error: {str(e)}"

    return render_template('index.html', prediction=prediction, error=error)

if __name__ == '__main__':
    app.run(debug=True)
