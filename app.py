import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import io
import base64

# ===== KONFIGURASI YANG BISA DIUBAH =====
# Path ke model pickle Anda
MODEL_PATH = "stack_tuned.pkl"  # Ubah sesuai lokasi model Anda

# Kolom yang diperlukan untuk prediksi (sesuaikan dengan model Anda)
REQUIRED_COLUMNS = [
    'Age', 'Attrition', 'BusinessTravel', 'DailyRate', 'Department',
       'DistanceFromHome', 'EducationField', 'EnvironmentSatisfaction',
       'HourlyRate', 'JobInvolvement', 'JobRole', 'JobSatisfaction',
       'MaritalStatus', 'MonthlyIncome', 'MonthlyRate', 'OverTime',
       'StockOptionLevel', 'TotalWorkingYears', 'TrainingTimesLastYear',
       'WorkLifeBalance', 'YearsInCurrentRole', 'ExperienceRatio',
       'IncomePerYearExp', 'TenureSatisfaction'
]

# Kolom wajib untuk identifikasi employee
EMPLOYEE_ID_COLS = ['DailyRate', 'EducationField']  # Sesuaikan dengan data Anda

# Threshold attrition untuk kategorisasi
HIGH_RISK_THRESHOLD = 0.7  # Ubah sesuai kebutuhan
MEDIUM_RISK_THRESHOLD = 0.4
# ========================================

# Page configuration
st.set_page_config(
    page_title="Attrition Prediction Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load model
@st.cache_resource
def load_model():
    try:
        with open(MODEL_PATH, 'rb') as file:
            model = pickle.load(file)
        return model
    except FileNotFoundError:
        st.error(f"Model file tidak ditemukan di path: {MODEL_PATH}")
        st.info("Pastikan file model.pkl tersedia di direktori yang sama dengan app.py")
        return None
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

# Initialize session state
if 'employee_data' not in st.session_state:
    st.session_state.employee_data = pd.DataFrame()
if 'predictions' not in st.session_state:
    st.session_state.predictions = pd.DataFrame()

# Helper functions
def validate_data(df):
    """Validasi format data yang diupload"""
    errors = []
    
    # Check if required employee identification columns exist
    missing_id_cols = [col for col in EMPLOYEE_ID_COLS if col not in df.columns]
    if missing_id_cols:
        errors.append(f"Kolom identifikasi employee tidak ditemukan: {missing_id_cols}")
    
    # Check if required prediction columns exist
    missing_pred_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_pred_cols:
        errors.append(f"Kolom untuk prediksi tidak ditemukan: {missing_pred_cols}")
    
    # Check for empty data
    if df.empty:
        errors.append("Data kosong")
    
    # Check for duplicate employee numbers
    if 'EmployeeNumber' in df.columns and df['EmployeeNumber'].duplicated().any():
        errors.append("Terdapat EmployeeNumber yang duplikat")
    
    return errors

def make_predictions(df, model):
    """Membuat prediksi attrition"""
    try:
        # Prepare data for prediction (hanya kolom yang diperlukan)
        prediction_data = df[REQUIRED_COLUMNS].copy()
        
        # Handle categorical variables (sesuaikan dengan preprocessing model Anda)
        # CATATAN: Ini adalah contoh preprocessing, sesuaikan dengan model Anda
        categorical_cols = prediction_data.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            prediction_data[col] = pd.Categorical(prediction_data[col]).codes
        
        # Make predictions
        predictions = model.predict_proba(prediction_data)[:, 1]  # Probability of attrition
        
        # Create result dataframe
        result_df = df[EMPLOYEE_ID_COLS].copy()
        result_df['Attrition_Probability'] = predictions
        result_df['Risk_Level'] = pd.cut(
            predictions,
            bins=[0, MEDIUM_RISK_THRESHOLD, HIGH_RISK_THRESHOLD, 1],
            labels=['Low', 'Medium', 'High'],
            include_lowest=True
        )
        
        return result_df
    except Exception as e:
        st.error(f"Error dalam prediksi: {str(e)}")
        return pd.DataFrame()

def export_to_excel(overview_data, employee_data):
    """Export data ke Excel"""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        overview_data.to_excel(writer, sheet_name='Overview', index=False)
        employee_data.to_excel(writer, sheet_name='Employee_Risk_List', index=False)
    return output.getvalue()

# Sidebar
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio(
    "Pilih Menu:",
    ["📤 Data Check & Upload", "📈 Overview Dashboard"]
)

# Main content
if page == "📤 Data Check & Upload":
    st.title("📤 Data Check & Upload")
    st.markdown("---")
    
    # Upload methods
    st.subheader("🔄 Metode Upload Data")
    upload_method = st.radio(
        "Pilih metode upload:",
        ["📁 Upload File (CSV/XLSX)", "✏️ Input Manual"]
    )
    
    if upload_method == "📁 Upload File (CSV/XLSX)":
        st.subheader("📁 Upload File Data Employee")
        
        uploaded_file = st.file_uploader(
            "Drag and drop file atau browse file",
            type=['csv', 'xlsx', 'xls'],
            help="File harus berformat CSV atau Excel dengan kolom yang sesuai"
        )
        
        if uploaded_file is not None:
            try:
                # Read file
                if uploaded_file.name.endswith('.csv'):
                    df = pd.read_csv(uploaded_file)
                else:
                    df = pd.read_excel(uploaded_file)
                
                st.success("✅ File berhasil dibaca!")
                
                # Show preview
                st.subheader("👀 Preview Data")
                st.dataframe(df.head())
                
                # Validate data
                validation_errors = validate_data(df)
                
                if st.button("🚀 Submit Data", type="primary"):
                    if not validation_errors:
                        # Load model and make predictions
                        model = load_model()
                        if model is not None:
                            st.session_state.employee_data = df
                            st.session_state.predictions = make_predictions(df, model)
                            st.success("✅ Data berhasil diproses dan prediksi telah dibuat!")
                        else:
                            st.error("❌ Gagal memuat model prediksi")
                    else:
                        st.error("❌ Data ditolak karena kesalahan format:")
                        for error in validation_errors:
                            st.write(f"• {error}")
                
            except Exception as e:
                st.error(f"❌ Error membaca file: {str(e)}")
    
    else:  # Manual input
        st.subheader("✏️ Input Data Manual")
        st.info("Fitur input manual - implementasi detail bisa dikustomisasi sesuai kebutuhan")
        
        # AREA YANG BISA DIKUSTOMISASI - Form input manual
        with st.form("manual_input_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                emp_number = st.text_input("Employee Number*")
                emp_name = st.text_input("Nama Employee*")
                age = st.number_input("Age", min_value=18, max_value=65, value=30)
                department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
            
            with col2:
                monthly_income = st.number_input("Monthly Income", min_value=0, value=5000)
                job_satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 3)
                work_life_balance = st.slider("Work Life Balance (1-4)", 1, 4, 3)
                years_at_company = st.number_input("Years at Company", min_value=0, value=5)
            
            submitted = st.form_submit_button("➕ Tambah Employee")
            
            if submitted and emp_number and emp_name:
                st.success("✅ Data employee berhasil ditambahkan!")
                # Implementasi penyimpanan data manual bisa ditambahkan di sini
    
    # Display current employee data
    if not st.session_state.employee_data.empty:
        st.markdown("---")
        st.subheader("👥 Daftar Employee")
        
        # Search functionality
        search_term = st.text_input("🔍 Cari nama employee:", placeholder="Ketik nama employee...")
        
        # Filter data based on search
        display_data = st.session_state.employee_data.copy()
        if search_term:
            if 'Name' in display_data.columns:
                display_data = display_data[
                    display_data['Name'].str.contains(search_term, case=False, na=False)
                ]
        
        # Display employee list with delete functionality
        if not display_data.empty:
            for idx, row in display_data.iterrows():
                col1, col2, col3 = st.columns([3, 2, 1])
                
                with col1:
                    if 'Name' in row:
                        st.write(f"👤 **{row['Name']}**")
                    else:
                        st.write(f"👤 **Employee {idx}**")
                
                with col2:
                    if 'EmployeeNumber' in row:
                        st.write(f"ID: {row['EmployeeNumber']}")
                
                with col3:
                    if st.button(f"🗑️ Delete", key=f"delete_{idx}"):
                        # Remove employee from data
                        st.session_state.employee_data = st.session_state.employee_data.drop(idx).reset_index(drop=True)
                        st.rerun()
        else:
            st.info("Tidak ada employee yang ditemukan dengan kriteria pencarian tersebut.")

elif page == "📈 Overview Dashboard":
    st.title("📈 Overview Dashboard")
    st.markdown("---")
    
    # Check if data exists
    if st.session_state.predictions.empty:
        st.warning("⚠️ Tidak ada data prediksi. Silakan upload data terlebih dahulu di menu 'Data Check & Upload'.")
    else:
        # Sub-navigation for overview pages
        overview_page = st.selectbox(
            "📋 Pilih halaman:",
            ["📊 Overall Overview", "📋 Employee Risk List"]
        )
        
        if overview_page == "📊 Overall Overview":
            st.subheader("📊 Overall Overview & Attrition Rate")
            
            # Calculate metrics
            total_employees = len(st.session_state.predictions)
            high_risk_count = len(st.session_state.predictions[
                st.session_state.predictions['Risk_Level'] == 'High'
            ])
            medium_risk_count = len(st.session_state.predictions[
                st.session_state.predictions['Risk_Level'] == 'Medium'
            ])
            low_risk_count = len(st.session_state.predictions[
                st.session_state.predictions['Risk_Level'] == 'Low'
            ])
            
            avg_attrition_prob = st.session_state.predictions['Attrition_Probability'].mean()
            
            # Display metrics
            col1, col2, col3, col4, col5 = st.columns(5)
            
            with col1:
                st.metric("👥 Total Employee", total_employees)
            
            with col2:
                st.metric(
                    "🔴 High Risk", 
                    high_risk_count,
                    delta=f"{(high_risk_count/total_employees*100):.1f}%"
                )
            
            with col3:
                st.metric(
                    "🟡 Medium Risk", 
                    medium_risk_count,
                    delta=f"{(medium_risk_count/total_employees*100):.1f}%"
                )
            
            with col4:
                st.metric(
                    "🟢 Low Risk", 
                    low_risk_count,
                    delta=f"{(low_risk_count/total_employees*100):.1f}%"
                )
            
            with col5:
                st.metric(
                    "📊 Avg Attrition Rate", 
                    f"{avg_attrition_prob:.1%}"
                )
            
            # Visualizations
            col1, col2 = st.columns(2)
            
            with col1:
                # Risk level distribution pie chart
                risk_counts = st.session_state.predictions['Risk_Level'].value_counts()
                fig_pie = px.pie(
                    values=risk_counts.values,
                    names=risk_counts.index,
                    title="📊 Distribusi Risk Level",
                    color_discrete_map={
                        'Low': '#90EE90',
                        'Medium': '#FFD700',
                        'High': '#FF6B6B'
                    }
                )
                st.plotly_chart(fig_pie, use_container_width=True)
            
            with col2:
                # Attrition probability distribution
                fig_hist = px.histogram(
                    st.session_state.predictions,
                    x='Attrition_Probability',
                    title="📈 Distribusi Probabilitas Attrition",
                    nbins=20,
                    color_discrete_sequence=['#4CAF50']
                )
                fig_hist.update_layout(
                    xaxis_title="Attrition Probability",
                    yaxis_title="Jumlah Employee"
                )
                st.plotly_chart(fig_hist, use_container_width=True)
        
        else:  # Employee Risk List
            st.subheader("📋 Employee Risk List")
            st.write("Daftar employee diurutkan berdasarkan tingkat risiko attrition (tertinggi ke terendah)")
            
            # Sort by attrition probability (descending)
            sorted_predictions = st.session_state.predictions.sort_values(
                'Attrition_Probability', 
                ascending=False
            ).reset_index(drop=True)
            
            # Add ranking
            sorted_predictions['Rank'] = range(1, len(sorted_predictions) + 1)
            
            # Format probability as percentage
            display_df = sorted_predictions.copy()
            display_df['Attrition_Probability'] = display_df['Attrition_Probability'].apply(
                lambda x: f"{x:.1%}"
            )
            
            # Reorder columns
            column_order = ['Rank', 'EmployeeNumber', 'Name', 'Attrition_Probability', 'Risk_Level']
            available_columns = [col for col in column_order if col in display_df.columns]
            display_df = display_df[available_columns]
            
            # Color coding for risk levels
            def highlight_risk(val):
                if val == 'High':
                    return 'background-color: #ffebee; color: #c62828'
                elif val == 'Medium':
                    return 'background-color: #fff8e1; color: #f57f17'
                elif val == 'Low':
                    return 'background-color: #e8f5e8; color: #2e7d32'
                return ''
            
            styled_df = display_df.style.applymap(
                highlight_risk, 
                subset=['Risk_Level'] if 'Risk_Level' in display_df.columns else []
            )
            
            st.dataframe(
                styled_df,
                use_container_width=True,
                height=400
            )
        
        # Export functionality
        st.markdown("---")
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            if st.button("📤 Export to Excel", type="primary"):
                # Prepare overview data
                overview_data = pd.DataFrame({
                    'Metric': ['Total Employees', 'High Risk', 'Medium Risk', 'Low Risk', 'Average Attrition Rate'],
                    'Value': [
                        total_employees,
                        high_risk_count,
                        medium_risk_count,
                        low_risk_count,
                        f"{avg_attrition_prob:.1%}"
                    ]
                })
                
                # Export data
                excel_data = export_to_excel(overview_data, sorted_predictions)
                
                st.download_button(
                    label="📥 Download Excel File",
                    data=excel_data,
                    file_name=f"attrition_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
        
        with col2:
            st.info(f"📊 Data terakhir diperbarui: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666; font-size: 12px;'>
        🔮 Attrition Prediction Dashboard | Built with Streamlit
    </div>
    """, 
    unsafe_allow_html=True
)