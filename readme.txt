============================================================
  NutriGaze – Fruit Freshness Detection Web App
  README
============================================================

DESCRIPTION
-----------
NutriGaze is an AI-powered web application that classifies
fruits as Fresh or Rotten using a fine-tuned VGG16 model.

FOLDER STRUCTURE
----------------
SmartNutrition/
├── static/
│   ├── assets/       ← CSS, JS, images (if any)
│   ├── forms/        ← Contact form handler (optional)
│   └── uploads/      ← Auto-created. Stores uploaded images.
├── templates/
│   ├── index.html           ← Main landing page
│   ├── ipython.html         ← Predict / image upload page
│   ├── blog.html            ← Blog listing page
│   ├── blog-single.html     ← Single blog post
│   └── portfolio-details.html ← Project details page
├── app.py                   ← Flask backend
├── classes (1).json         ← Class index map (from training)
├── fruit_freshness_vgg16_model.h5  ← Trained Keras model
└── readme.txt               ← This file


MODEL DOWNLOAD
--------------
The .h5 model file is too large for GitHub (100MB+ limit).
Download it from Google Drive:
👉 https://drive.google.com/file/d/19rlEeYarwXynWXXC9YWezNq6NDFyoM4i/view?usp=drive_link

After downloading, place it in the SmartNutrition/ root folder
alongside app.py before running the app.



REQUIREMENTS
------------
  Python 3.8+
  Flask
  TensorFlow >= 2.8
  Pillow
  numpy

INSTALL DEPENDENCIES
--------------------
  pip install flask tensorflow pillow numpy

HOW TO RUN
----------
1. Make sure fruit_freshness_vgg16_model.h5 and
   classes (1).json are in the root folder.

2. Run the Flask app:
     python app.py

3. Open your browser and go to:
     http://localhost:5000

ROUTES
------
  /                  → Home page (index.html)
  /predict-page      → Image upload & prediction (ipython.html)
  /blog              → Blog listing
  /blog-single       → Single blog post
  /portfolio-details → Project details
  /predict           → POST endpoint for model inference

MODEL CLASSES
-------------
  The model predicts 6 classes:
    Fresh_Apple, Rotten_Apple
    Fresh_Banana, Rotten_Banana
    Fresh_Strawberry, Rotten_Strawberry

  Results are colour-coded on the predict page:
    Green = Fresh   |   Red = Rotten

NOTES
-----
- The classes (1).json file must match the class_indices
  used during training (flow_from_directory order).
- If the model file is missing, the app runs in Demo Mode
  and returns a placeholder result.

============================================================