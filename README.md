# hERG Toxicity Predictor (Pharma AI)

This is a Streamlit application that predicts the potential cardiotoxicity (hERG binding) of chemical compounds using a Random Forest machine learning model trained on data from the ChEMBL database.

## How to Deploy to Streamlit Community Cloud (via GitHub)

1. **Create a new GitHub Repository:**
   Go to GitHub and create a new public (or private) repository.

2. **Upload the files:**
   Upload `app.py`, `requirements.txt`, and this `README.md` to your new repository. Commit the changes.

3. **Deploy on Streamlit Cloud:**
   - Go to [share.streamlit.io](https://share.streamlit.io/) and log in with your GitHub account.
   - Click **"New app"**.
   - Select the repository, branch (usually `main` or `master`), and set the main file path to `app.py`.
   - Click **"Deploy"**.

Streamlit Cloud will automatically read `requirements.txt`, install the necessary libraries, and launch your application!

## Note on First Run
On the very first run, the app will connect to the ChEMBL database, download 1000 records, train the model, and save `herg_model.pkl` and `smiles_data.csv`. This might take a couple of minutes. Subsequent runs will load the saved model instantly.
