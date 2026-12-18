# Plant-Disease-Detector 
A Deep Learning project that detects plant diseases from leaf images using CNN.

**Model Accuracy: 88.65% Validation Accuracy | 15 Classes | Dataset: PlantVillage**

## Live Demo
[Click Here To Try The App](https://plant-disease-detector-4ectqkhrh92uqw9puc4ywf.streamlit.app/)

## How To Test
1. Download  a leaf photo of Tomato / Potato / Pepper from google  
2. Open the app link and upload the downloaded photo
3. Click on the predict button 
4. Model will predict the disease name

## Tech Stack
- Python
- TensorFlow / Keras - CNN Model
- Streamlit - Web App
- Google Colab - Training
- Google Drive - Model Hosting (gdown)

## Dataset
PlantVillage Dataset from Kaggle
- Total Classes: 15 (Pepper, Potato, Tomato)
- Train: 80% | Validation: 20%

## Project Structure
- `app.py` - Streamlit Web App
- `requirements.txt` - Required Libraries
- `README.md` - Project Details
- Model file is hosted on Google Drive 

##  How To Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
