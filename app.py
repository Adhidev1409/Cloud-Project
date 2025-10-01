"""
Microservices Fault Prediction System - Main Dashboard
"""
import streamlit as st
import pandas as pd
import numpy as np
import time
from datetime import datetime, timedelta
import threading

# Import custom modules
from core.database import Database
from core.log_collector import LogCollector
from core.preprocessor import LogPreprocessor
from core.analytics import Analytics
from core.ml_model import FaultPredictor
from utils.service_manager import ServiceManager

# Page configuration
st.set_page_config(
    page_title="Microservices Fault Prediction System",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize components
@st.cache_resource
def init_components():
    """Initialize all system components"""
    db = Database()
    log_collector = LogCollector()
    preprocessor = LogPreprocessor()
    analytics = Analytics()
    predictor = FaultPredictor()
    service_manager = ServiceManager()
    
    # Try to load existing model
    predictor.load_model()
    
    return db, log_collector, preprocessor, analytics, predictor, service_manager

db, log_collector, preprocessor, analytics, predictor, service_manager = init_components()

# Initialize session state
if 'services_started' not in st.session_state:
    st.session_state.services_started = False
if 'last_training_time' not in st.session_state:
    st.session_state.last_training_time = None
if 'auto_refresh' not in st.session_state:
    st.session_state.auto_refresh = True
if 'alert_threshold' not in st.session_state:
    st.session_state.alert_threshold = 0.7

# Title and description
st.title("🔧 Microservices Fault Prediction System")
st.markdown("Real-time monitoring and AI-powered fault prediction for microservices")

# Sidebar
with st.sidebar:
    st.header("System Control")
    
    # Service Management
    st.subheader("🚀 Service Management")
    
    if not st.session_state.services_started:
        if st.button("Start All Services", type="primary"):
            with st.spinner("Starting microservices..."):
                service_manager.start_all_services()
                st.session_state.services_started = True
                time.sleep(2)
                st.success("Services started!")
                st.rerun()
    else:
        if st.button("Stop All Services", type="secondary"):
            service_manager.stop_all_services()
            st.session_state.services_started = False
            st.success("Services stopped!")
            st.rerun()
    
    # Traffic Simulation
    st.subheader("📊 Traffic Simulation")
    num_requests = st.slider("Number of requests", 10, 100, 20)
    
    if st.button("Simulate Traffic"):
        if st.session_state.services_started:
            with st.spinner(f"Simulating {num_requests} requests..."):
                results = service_manager.simulate_traffic(num_requests)
                success_count = sum(1 for r in results if r['success'])
                st.success(f"Sent {num_requests} requests: {success_count} successful, {num_requests - success_count} failed")
                time.sleep(1)
                st.rerun()
        else:
            st.error("Please start services first!")
    
    # Model Training
    st.subheader("🤖 ML Model")
    
    if st.button("Train Model"):
        with st.spinner("Training model..."):
            # Get logs for training
            logs = db.get_logs_for_ml()
            
            if len(logs) < 50:
                st.error(f"Need at least 50 logs for training. Currently have {len(logs)} logs.")
            else:
                # Preprocess
                df = preprocessor.preprocess_logs(logs)
                feature_columns = preprocessor.get_feature_columns()
                
                # Train
                metrics = predictor.train_model(df, feature_columns)
                
                if metrics:
                    st.session_state.last_training_time = datetime.now()
                    st.success(f"Model trained! Accuracy: {metrics['accuracy']:.3f}, F1-Score: {metrics['f1_score']:.3f}")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error("Training failed. Check data quality.")
    
    if st.session_state.last_training_time:
        st.info(f"Last trained: {st.session_state.last_training_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Settings
    st.subheader("⚙️ Settings")
    st.session_state.auto_refresh = st.checkbox("Auto-refresh", value=st.session_state.auto_refresh)
    st.session_state.alert_threshold = st.slider(
        "Alert threshold",
        0.0, 1.0, st.session_state.alert_threshold,
        help="Trigger alerts when failure probability exceeds this value"
    )
    
    if st.button("Clear All Logs"):
        if st.confirm("Are you sure? This cannot be undone."):
            db.clear_logs()
            st.success("All logs cleared!")
            st.rerun()

# Main content tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Dashboard",
    "📝 Real-time Logs",
    "📈 Analytics",
    "🤖 ML Predictions",
    "🔍 Service Status"
])

# Tab 1: Dashboard Overview
with tab1:
    st.header("System Overview")
    
    # Get recent logs
    logs = db.get_all_logs(limit=1000)
    
    if logs:
        df = preprocessor.preprocess_logs(logs)
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        total_requests = len(df)
        total_failures = df['is_failure'].sum()
        avg_latency = df['latency'].mean()
        error_rate = (total_failures / total_requests * 100) if total_requests > 0 else 0
        
        with col1:
            st.metric("Total Requests", f"{total_requests:,}")
        with col2:
            st.metric("Total Failures", f"{total_failures:,}")
        with col3:
            st.metric("Avg Latency", f"{avg_latency:.2f}ms")
        with col4:
            st.metric("Error Rate", f"{error_rate:.2f}%")
        
        # Service metrics
        st.subheader("Service Metrics")
        metrics = analytics.calculate_service_metrics(df)
        
        metrics_df = pd.DataFrame(metrics).T
        metrics_df = metrics_df.round(2)
        st.dataframe(metrics_df, use_container_width=True)
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            latency_fig = analytics.create_latency_chart(df)
            st.plotly_chart(latency_fig, use_container_width=True)
        
        with col2:
            error_fig = analytics.create_error_rate_chart(df)
            st.plotly_chart(error_fig, use_container_width=True)
        
        # Trend chart
        trend_fig = analytics.create_trend_chart(df)
        st.plotly_chart(trend_fig, use_container_width=True)
        
    else:
        st.info("No logs available yet. Start services and simulate some traffic!")

# Tab 2: Real-time Logs
with tab2:
    st.header("Real-time Log Stream")
    
    # Filter options
    col1, col2, col3 = st.columns(3)
    
    with col1:
        log_limit = st.selectbox("Show last", [50, 100, 200, 500], index=1)
    
    with col2:
        services = ['All'] + list(set([log['service_name'] for log in db.get_all_logs(limit=10)]))
        selected_service = st.selectbox("Filter by service", services)
    
    with col3:
        show_errors_only = st.checkbox("Show errors only")
    
    # Get logs
    if selected_service == 'All':
        logs = db.get_all_logs(limit=log_limit)
    else:
        logs = db.get_logs_by_service(selected_service, limit=log_limit)
    
    if logs:
        df = pd.DataFrame(logs)
        
        # Filter errors if needed
        if show_errors_only:
            df = df[(df['response_code'] >= 400) | (df['error_type'].notna())]
        
        # Display logs
        st.dataframe(
            df[['timestamp', 'service_name', 'request_type', 'endpoint', 'response_code', 'latency', 'error_type']],
            use_container_width=True,
            height=400
        )
        
        st.caption(f"Showing {len(df)} logs")
    else:
        st.info("No logs available")

# Tab 3: Analytics
with tab3:
    st.header("Detailed Analytics")
    
    logs = db.get_all_logs(limit=1000)
    
    if logs:
        df = preprocessor.preprocess_logs(logs)
        
        # Request type distribution
        col1, col2 = st.columns(2)
        
        with col1:
            request_fig = analytics.create_request_type_chart(df)
            st.plotly_chart(request_fig, use_container_width=True)
        
        with col2:
            response_fig = analytics.create_response_code_chart(df)
            st.plotly_chart(response_fig, use_container_width=True)
        
        # Latency distribution
        latency_dist_fig = analytics.create_latency_distribution(df)
        st.plotly_chart(latency_dist_fig, use_container_width=True)
        
        # Error type analysis
        if df['error_type'].notna().any():
            st.subheader("Error Type Distribution")
            error_counts = df[df['error_type'].notna()]['error_type'].value_counts()
            st.bar_chart(error_counts)
    else:
        st.info("No data available for analytics")

# Tab 4: ML Predictions
with tab4:
    st.header("Machine Learning Predictions")
    
    if predictor.is_trained:
        logs = db.get_logs_for_ml()
        
        if logs:
            df = preprocessor.preprocess_logs(logs)
            
            # Service predictions
            st.subheader("🎯 Current Failure Predictions by Service")
            
            service_predictions = predictor.predict_by_service(df)
            
            # Display predictions with alerts
            for service, prob in service_predictions.items():
                col1, col2, col3 = st.columns([2, 1, 1])
                
                with col1:
                    st.write(f"**{service}**")
                
                with col2:
                    st.progress(prob)
                
                with col3:
                    if prob >= st.session_state.alert_threshold:
                        st.error(f"⚠️ {prob:.1%} risk")
                    elif prob >= 0.5:
                        st.warning(f"⚡ {prob:.1%} risk")
                    else:
                        st.success(f"✓ {prob:.1%} risk")
            
            # Active alerts
            high_risk_services = {s: p for s, p in service_predictions.items() 
                                if p >= st.session_state.alert_threshold}
            
            if high_risk_services:
                st.subheader("🚨 Active Alerts")
                for service, prob in high_risk_services.items():
                    st.error(f"**{service}** has high failure probability: {prob:.1%}")
            
            # Model performance
            st.subheader("📊 Model Performance")
            
            # Feature importance
            feature_importance = predictor.get_feature_importance()
            if feature_importance:
                st.write("**Top 10 Important Features:**")
                top_features = dict(list(feature_importance.items())[:10])
                st.bar_chart(top_features)
            
            # Model metrics (if available from last training)
            if hasattr(predictor, 'model') and predictor.model is not None:
                st.write("**Model Information:**")
                st.write(f"- Algorithm: Random Forest")
                st.write(f"- Number of features: {len(predictor.feature_columns)}")
                st.write(f"- Training samples: {len(df)}")
        else:
            st.info("No data available for predictions")
    else:
        st.warning("Model not trained yet. Please train the model using the sidebar.")

# Tab 5: Service Status
with tab5:
    st.header("Service Health Status")
    
    if st.session_state.services_started:
        status = service_manager.get_service_status()
        
        for service_name, info in status.items():
            col1, col2, col3 = st.columns([2, 1, 1])
            
            with col1:
                st.write(f"**{service_name}**")
            
            with col2:
                st.write(f"Port: {info['port']}")
            
            with col3:
                if info['running']:
                    st.success("✓ Running")
                else:
                    st.error("✗ Down")
    else:
        st.info("Services not started. Use the sidebar to start services.")

# Auto-refresh
if st.session_state.auto_refresh:
    time.sleep(3)
    st.rerun()
