import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from chembl_webresource_client.new_client import new_client
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor

# --- 1. Model Training / Loading Setup ---
@st.cache_resource
def get_model():
    model_path = 'herg_model.pkl'
    data_path = 'smiles_data.csv'
    
    if not os.path.exists(model_path) or not os.path.exists(data_path):
        with st.spinner("Fetching data and training the model for the first time (this takes a moment)..."):
            target = new_client.target
            activity = new_client.activity
            herg_target = target.filter(target_synonym='HERG').only('target_chembl_id')[0]
            results = activity.filter(target_chembl_id=herg_target['target_chembl_id'], standard_type="IC50").only('canonical_smiles', 'standard_value')
            
            df = pd.DataFrame(list(results[:1000])).dropna()
            df['standard_value'] = pd.to_numeric(df['standard_value'])
            df['pIC50'] = -np.log10(df['standard_value'] * 1e-9)
            df['canonical_smiles'].to_csv(data_path, index=False)
            
            mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
            X = np.array([np.array(mfpgen.GetFingerprint(Chem.MolFromSmiles(s))) for s in df['canonical_smiles']])
            y = df['pIC50'].values
            
            model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, y)
            joblib.dump(model, model_path)
            
    return joblib.load(model_path), pd.read_csv(data_path)['canonical_smiles'].tolist()

try:
    model, random_smiles_list = get_model()
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
except Exception as e:
    st.error(f"Error loading model or data: {e}")
    st.stop()

# --- 2. Streamlit UI ---
st.set_page_config(page_title="Toxicity Predictor", page_icon="💊")
st.title("💊 hERG Toxicity Predictor (Pharma AI)")
st.markdown("Predict the potential cardiotoxicity of chemical compounds using Machine Learning.")

options = {
    "Select an option...": "",
    "🎲 Generate Random Drug": "RANDOM",
    "✍️ Input SMILES Manually": "MANUAL",
    "Aspirin": "CC(=O)OC1=CC=CC=C1C(=O)O",
    "Caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "Paracetamol": "CC(=O)NC1=CC=C(O)C=C1",
    "Astemizole (Toxic)": "CC1=CC=C(C=C1)C2CCN(CC2)CCC3=CC=C(C=C3)NC4=NC5=CC=CC=C5N4",
    "Atorvastatin": "CC(C)c1c(C(=O)Nc2ccccc2)c(c(n1CCC(O)CC(O)CC(=O)O)c3ccc(F)cc3)c4ccc(F)cc4"
}

selection = st.selectbox("Select Option:", list(options.keys()))
input_smiles = ""

if selection == "🎲 Generate Random Drug":
    if st.button("🎲 Generate Random SMILES"):
        st.session_state.r_smiles = np.random.choice(random_smiles_list)
    input_smiles = st.text_input("Generated SMILES:", value=st.session_state.get('r_smiles', ''))
elif selection == "✍️ Input SMILES Manually":
    input_smiles = st.text_input("Enter SMILES:", placeholder="e.g. C1CCCCC1")
else:
    input_smiles = st.text_input("SMILES:", value=options[selection], disabled=(selection=="Select an option..."))

if st.button("🚀 Predict Toxicity", type="primary"):
    input_smiles = input_smiles.strip()
    if not input_smiles: 
        st.warning("⚠️ Please select a drug or enter a valid SMILES string first.")
    else:
        mol = Chem.MolFromSmiles(input_smiles)
        if not mol: 
            st.error("⚠️ Invalid SMILES string! Please check your input.")
        else:
            fp = np.array(mfpgen.GetFingerprint(mol))
            pred = model.predict([fp])[0]
            
            st.markdown("---")
            st.subheader(f"Prediction Result (pIC50): {pred:.2f} / 10")
            
            if pred > 6: 
                st.error("⚠️ **Warning:** High probability of hERG binding (Potential Cardiotoxicity).")
            else: 
                st.success("✅ **Reassurance:** No strong indicators of cardiotoxicity.")
