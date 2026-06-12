import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ----------------------------------------------------
# PAGE CONFIGURATION & STYLING
# ----------------------------------------------------
st.set_page_config(page_title="Smart Retail Forecast & Inventory AI", layout="wide", page_icon="📈")

# ----------------------------------------------------
# 1. ADVANCED DATA PIPELINE (Simulating Real Retail Data)
# ----------------------------------------------------
@st.cache_data
def generate_advanced_retail_data():
    np.random.seed(42)
    
    start_date = datetime(2024, 1, 1)
    date_list = [start_date + timedelta(days=x) for x in range(730)]
    
    products = ['Electronics', 'Apparel', 'Home Appliances', 'Groceries']
    all_data = []
    
    for prod in products:
        base_sales = {'Electronics': 150, 'Apparel': 90, 'Home Appliances': 120, 'Groceries': 200}[prod]
        base_price = {'Electronics': 500, 'Apparel': 40, 'Home Appliances': 300, 'Groceries': 15}[prod]
        
        for idx, dt in enumerate(date_list):
            weekend_boost = 1.35 if dt.weekday() >= 5 else 1.0
            holiday_boost = 1.5 if dt.month in [10, 11, 12] else 1.0
            noise = np.random.normal(1, 0.15)
            
            units_sold = int(base_sales * weekend_boost * holiday_boost * noise)
            revenue = units_sold * base_price
    
            stock_received = int(base_sales * 1.2) if idx % 7 == 0 else 0
            
            all_data.append({
                'Date': dt,
                'Product_Category': prod,
                'Units_Sold': max(10, units_sold),
                'Unit_Price': base_price,
                'Revenue': max(150, revenue),
                'Discount_Percent': np.random.choice([0, 5, 10, 20], p=[0.5, 0.3, 0.1, 0.1]),
                'Current_Stock_Level': np.random.randint(50, 500)
            })
            
    return pd.DataFrame(all_data)

df_raw = generate_advanced_retail_data()

# ----------------------------------------------------
# 2. FEATURE ENGINEERING & ML TRAINING (Time Series Forecasting)
# ----------------------------------------------------
@st.cache_resource
def train_forecasting_model(data, product_selected):
    prod_df = data[data['Product_Category'] == product_selected].copy().sort_values('Date')
    
    prod_df['Day_Of_Week'] = prod_df['Date'].dt.dayofweek
    prod_df['Month'] = prod_df['Date'].dt.month
    prod_df['Day_Of_Month'] = prod_df['Date'].dt.day
    
    prod_df['Lag_1_Day'] = prod_df['Units_Sold'].shift(1)
    prod_df['Lag_7_Days'] = prod_df['Units_Sold'].shift(7)
    prod_df = prod_df.dropna()
    
    features = ['Day_Of_Week', 'Month', 'Day_Of_Month', 'Lag_1_Day', 'Lag_7_Days']
    X = prod_df[features]
    y = prod_df['Units_Sold']
    
    X_train, X_test = X.iloc[:-60], X.iloc[-60:]
    y_train, y_test = y.iloc[:-60], y.iloc[-60:]
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Metrics
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    
    return model, mae, r2, prod_df.iloc[-1]['Units_Sold'], prod_df.iloc[-1]['Current_Stock_Level']

# ----------------------------------------------------
# 3. UI LAYOUT & DASHBOARD INTERFACES
# ----------------------------------------------------
st.title("🏬 AI-Powered Retail Analytics & Smart Inventory Planner")
st.markdown("An advanced Analytics application combining **Time-Series ML Forecasting** with **Business Intelligence** for demand planning.")
st.markdown("---")

st.sidebar.header("🎯 Filter Control Center")
selected_product = st.sidebar.selectbox("Select Product Category", df_raw['Product_Category'].unique())

df_filtered = df_raw[df_raw['Product_Category'] == selected_product].copy()

model, mae, r2, last_day_sales, current_stock = train_forecasting_model(df_raw, selected_product)

tab1, tab2, tab3 = st.tabs(["📊 Diagnostic Analytics (BI)", "🔮 Demand Forecasting (AI)", "📦 Smart Inventory Management"])

# --- TAB 1: DIAGNOSTIC ANALYTICS ---
with tab1:
    st.subheader(f"Historical Analysis: {selected_product}")
    
    # KPIs Row
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Total Revenue Generated", f"${df_filtered['Revenue'].sum():,}")
    with c2:
        st.metric("Total Units Sold", f"{df_filtered['Units_Sold'].sum():,}")
    with c3:
        st.metric("Average Discount Given", f"{df_filtered['Discount_Percent'].mean():.1f}%")
      
    st.markdown("### Sales Trend Over Time")
    df_weekly = df_filtered.set_index('Date').resample('W').sum().reset_index()
    fig_trend = px.line(df_weekly, x='Date', y='Revenue', title="Weekly Revenue Growth Curve",
                        line_shape="spline", render_mode="svg", color_discrete_sequence=['#00CC96'])
    st.plotly_chart(fig_trend, use_container_width=True)
    
    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        df_dow = df_filtered.groupby(df_filtered['Date'].dt.day_name())['Units_Sold'].mean().reindex(
            ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']).reset_index()
        fig_dow = px.bar(df_dow, x='Date', y='Units_Sold', title="Average Demand by Day of Week (Weekly Seasonality)",
                         labels={'Date': 'Day of Week', 'Units_Sold': 'Avg Units Sold'}, color='Units_Sold', color_continuous_scale='Blues')
        st.plotly_chart(fig_dow, use_container_width=True)
        
    with col_chart2:
        fig_dist = px.histogram(df_filtered, x='Units_Sold', title="Order Size Distribution Density", 
                                nbins=30, color_discrete_sequence=['#636EFA'])
        st.plotly_chart(fig_dist, use_container_width=True)

# --- TAB 2: DEMAND FORECASTING ---
with tab2:
    st.subheader("🔮 7-Day Forward Demand Forecasting Engine")
    st.markdown("Using a **Random Forest Regressor** with historical lag-metrics to predict upcoming market demand.")
    
    mc1, mc2 = st.columns(2)
    with mc1:
        st.info(f"📊 **Model Mean Absolute Error (MAE):** {mae:.2f} units")
    with mc2:
        st.success(f"🎯 **Model R² Score (Variance Explained):** {r2*100:.1f}%")
        
    future_dates = [df_filtered['Date'].max() + timedelta(days=i) for i in range(1, 8)]
    future_preds = []
    
    temp_lag1 = last_day_sales
    for dt in future_dates:
        f_dow = dt.weekday()
        f_month = dt.month
        f_dom = dt.day
        f_lag7 = df_filtered.iloc[-7]['Units_Sold'] 
        
        pred_input = np.array([[f_dow, f_month, f_dom, temp_lag1, f_lag7]])
        pred_val = int(model.predict(pred_input)[0])
        future_preds.append(pred_val)
        temp_lag1 = pred_val
        
    df_forecast = pd.DataFrame({'Date': future_dates, 'Predicted_Demand': future_preds})
    
    df_past_recent = df_filtered.tail(30)
    
    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(x=df_past_recent['Date'], y=df_past_recent['Units_Sold'], name="Historical Actual Sales", line=dict(color="#636EFA")))
    fig_fc.add_trace(go.Scatter(x=df_forecast['Date'], y=df_forecast['Predicted_Demand'], name="AI Predicted Demand", line=dict(color="#EF553B", dash='dash')))
    fig_fc.update_layout(title="Next 7 Days Sales Forecast Projection", xaxis_title="Date", yaxis_title="Units")
    st.plotly_chart(fig_fc, use_container_width=True)
    
    st.write("📋 **Predicted Order Requirements table:**")
    st.dataframe(df_forecast.set_index('Date').T)

# --- TAB 3: SMART INVENTORY MANAGEMENT ---
with tab3:
    st.subheader("📦 AI Stock Optimization & Supply Chain Alert Panel")
    st.write("This automated framework matches current warehouse capacity against upcoming 7-day predicted demand.")
    
    total_predicted_demand_7_days = sum(future_preds)
    safety_stock_buffer = int(total_predicted_demand_7_days * 0.20)
    recommended_stock = total_predicted_demand_7_days + safety_stock_buffer
    
    ic1, ic2, ic3 = st.columns(3)
    with ic1:
        st.metric("Current Warehouse Stock", f"{current_stock} units")
    with ic2:
        st.metric("Predicted 7-Day Demand Volume", f"{total_predicted_demand_7_days} units")
    with ic3:
        st.metric("Recommended Stock (incl. Safety Buffer)", f"{recommended_stock} units")
        
    st.markdown("---")
    st.subheader("🚨 Automated Action Plan & Insights")
    
    if current_stock < total_predicted_demand_7_days:
        st.error(f"⚠️ **CRITICAL STOCKOUT RISK DETECTED!**")
        st.markdown(f"""
        * **Status:** Current Warehouse inventory (**{current_stock} units**) is insufficient to meet the projected AI demand of **{total_predicted_demand_7_days} units** over the next week.
        * **Urgent Action:** Restock at least **{recommended_stock - current_stock} units** immediately to avoid revenue loss.
        """)
    elif current_stock < recommended_stock:
        st.warning(f"⚡ **LOW SAFETY BUFFER WARNING**")
        st.markdown(f"""
        * **Status:** You have enough stock for the base demand, but you are falling below the recommended **20% safety buffer ({recommended_stock} units)**.
        * **Action Recommended:** Place a procurement order for **{recommended_stock - current_stock} units** to safeguard against surprise demand spikes.
        """)
    else:
        st.success(f"✅ **INVENTORY LEVELS HEALTHY**")
        st.markdown(f"""
        * **Status:** Current stock levels fully cover the 7-day forecast demand plus the recommended safety buffer. 
        * **Action Recommended:** No warehouse orders needed at this time. Overstocking risk is low.
        """)