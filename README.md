# Phishing Website Detection Using Machine Learning

## Overview
This project detects phishing websites using machine learning. It uses URL-based features to predict whether a website is phishing or legitimate.

## Project Structure
- **phishing_detector.py** – Python program for detection  
- **phishing_dataset.csv** – URL dataset  
- **phishing_detector_model.pkl** – saved trained model  
- **screenshot.png** – example output screenshot  

## Features Used
- URL length  
- Presence of "@" symbol  
- Number of dots  
- Use of HTTPS protocol  
- Number of slashes and hyphens  
- Length of the domain name  

## Results
- Random Forest Accuracy: ~97%  
- XGBoost Accuracy: ~97.2%  

## Usage
Run the detection program:
```bash
python3 phishing_detector.py
