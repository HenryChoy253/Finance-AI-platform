# filename: main.py
# Install requirements: pip install fastapi uvicorn yfinance sqlalchemy passlib[bcrypt] python-jose python-multipart pandas

from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, Integer, String
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from passlib.context import CryptContext
from datetime import datetime, timedelta
from pathlib import Path
import yfinance as yf
import random
import math
import pandas as pd
import os


SQLALCHEMY_DATABASE_URL = "sqlite:///./financial_platform.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    hashed_password = Column(String)

class StockRating(Base):
    __tablename__ = "stock_ratings"
    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String, index=True)
    rating = Column(Integer)  # 1-5 stars
    timestamp = Column(String)

Base.metadata.create_all(bind=engine)


pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")
app = FastAPI(title="FYP Financial AI Platform")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def load_predicted_data(symbol: str):
    """
    Load predicted data from CSV files in the predicted_next_3m_from_today folder.
    Returns a dictionary mapping dates to predicted close prices.
    """
    predicted_data = {}
    
    # Map symbol to CSV filename
    symbol_to_file = {
        "AAPL": "AAPL_predicted_next_3m_from_today.csv",
        "GOOG": "GOOG_predicted_next_3m_from_today.csv",
        "INTC": "INTC_predicted_next_3m_from_today.csv",
        "NVDA": "NVDA_predicted_next_3m_from_today.csv",
        "^IXIC": "^IXIC_predicted_next_3m_from_today.csv",
    }
    
    csv_filename = symbol_to_file.get(symbol.upper())
    if not csv_filename:
        return predicted_data
    
    # Construct path to the predicted CSV file
    # Assuming the CSV is in the parent directory's predicted_next_3m_from_today folder
    base_dir = Path(__file__).parent.parent
    csv_path = base_dir / "predicted_next_3m_from_today" / csv_filename
    
    if not csv_path.exists():
        print(f"[WARN] Predicted data file not found: {csv_path}")
        return predicted_data
    
    try:
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            date_str = str(row['Date']).strip()
            predicted_close = float(row['PredictedClose'])
            predicted_data[date_str] = round(predicted_close, 2)
        print(f"[OK] Loaded {len(predicted_data)} predicted data points for {symbol}")
    except Exception as e:
        print(f"[ERROR] Failed to load predicted data for {symbol}: {e}")
    
    return predicted_data


class UserCreate(BaseModel):
    username: str
    password: str

class LoginRequest(BaseModel):
    username: str
    password: str

class RatingRequest(BaseModel):
    rating: int  


def mock_lstm_prediction(ticker, current_price, days=7):
    """
    FYP NOTE: In the final version, load your .h5 file here.
    Currently, this simulates a prediction to make the UI work.
    Days parameter controls the prediction timeframe.
    """
    predictions = []
   
    last_price = current_price
   
    if days == 1:
        volatility_range = (-0.015, 0.015)  # 1 day: ±1.5%
    elif days <= 7:
        volatility_range = (-0.03, 0.035)   # 7 days: ±3.5%
    else:  # 30 days
        volatility_range = (-0.05, 0.08)    # 30 days: ±8%
    
    for i in range(1, days + 1):
      
        change = random.uniform(volatility_range[0], volatility_range[1]) 
        predicted_price = last_price * (1 + change)
        
        future_date = datetime.now() + timedelta(days=i)
        
        if days == 1:
            day_label = 'Today'
        elif days <= 7:
            day_label = f'Day {i}'
        else:  # 30 days
            week_num = (i - 1) // 7 + 1
            day_label = f'Week {week_num}'
        
        predictions.append({
            "day": day_label,
            "date": future_date.strftime("%Y-%m-%d"),
            "price": round(predicted_price, 2)
        })
        last_price = predicted_price
        
    return predictions


@app.get("/")
def root():
    return {"status": "Backend API is running"}

@app.post("/auth/register")
def register(user: UserCreate, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.username == user.username).first()
    if db_user:
        raise HTTPException(status_code=400, detail="Username already registered")
    hashed_password = pwd_context.hash(user.password)
    new_user = User(username=user.username, hashed_password=hashed_password)
    db.add(new_user)
    db.commit()
    return {"message": "User created successfully"}

@app.post("/auth/login")
def login(request: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == request.username).first()
    if not user or not pwd_context.verify(request.password, user.hashed_password):
        raise HTTPException(status_code=400, detail="Invalid credentials")
    return {"token": "fake-jwt-token-for-demo", "username": user.username}

@app.get("/market/predict/{symbol}")
def get_stock_prediction(symbol: str):
    try:
        print(f"Fetching real data for {symbol}...")
        
        
        stock = yf.Ticker(symbol)
        info = {}
        try:
            info = stock.get_info() or {}
        except Exception:
            info = {}
        hist = stock.history(period="1y")
        
        if hist.empty:
            raise HTTPException(status_code=404, detail=f"Stock {symbol} not found")

        # Load predicted data from CSV
        predicted_data = load_predicted_data(symbol)
        
        # Get today's date for comparison
        today = datetime.now().strftime("%Y-%m-%d")
        
        # Build data points - use actual for past dates, predicted for future dates
        data_points = []
        for date, row in hist.iterrows():
            date_str = date.strftime("%Y-%m-%d")
            actual_price = round(float(row['Close']), 2)
            
            # For past dates (before today), use actual price as predicted
            # For today and future dates, use predicted data if available
            if date_str < today and date_str in predicted_data:
                # Past date with predicted data available - use predicted
                predicted_price = predicted_data[date_str]
            elif date_str >= today and date_str in predicted_data:
                # Today or future date - use predicted
                predicted_price = predicted_data[date_str]
            else:
                # No predicted data available - use actual
                predicted_price = actual_price
            
            data_points.append({
                "date": date_str,
                "actual": actual_price,
                "predicted": predicted_price
            })
        
        # Add future predicted data points (dates beyond historical data)
        last_hist_date = hist.index[-1].strftime("%Y-%m-%d")
        for date_str, predicted_price in predicted_data.items():
            if date_str > last_hist_date:
                data_points.append({
                    "date": date_str,
                    "actual": None,  # No actual data for future dates
                    "predicted": predicted_price
                })

        def to_float(value):
            try:
                numeric = float(value)
                return numeric if not math.isnan(numeric) else None
            except Exception:
                return None

        latest_row = hist.iloc[-1]
        prev_row = hist.iloc[-2] if len(hist) > 1 else None
        previous_close = to_float(prev_row['Close']) if prev_row is not None else None
        open_price = to_float(latest_row['Open'])
        high_price = to_float(latest_row['High'])
        low_price = to_float(latest_row['Low'])
        volume = to_float(latest_row['Volume'])
        day_range = None
        if low_price is not None and high_price is not None:
            day_range = f"{round(low_price, 2)} - {round(high_price, 2)}"
        date_range = f"{hist.index[0].strftime('%Y-%m-%d')} to {hist.index[-1].strftime('%Y-%m-%d')}"


        # Find last two non-None actual prices for current and previous close
        actual_prices = [dp['actual'] for dp in data_points if dp['actual'] is not None]
        current_price = actual_prices[-1] if len(actual_prices) > 0 else None
        prev_close_val = actual_prices[-2] if len(actual_prices) > 1 else None

        print(f"[OK] {symbol}: Got {len(data_points)} historical data points, current price: ${current_price}")

        company_name = (
            info.get("shortName")
            or info.get("longName")
            or info.get("displayName")
            or None
        )
        
        return {
            "symbol": symbol.upper(),
            "company_name": company_name,
            "current_price": current_price,
            "data": data_points,
            "previous_close": round(prev_close_val, 2) if prev_close_val is not None else None,
            "open": round(open_price, 2) if open_price is not None else None,
            "high": round(high_price, 2) if high_price is not None else None,
            "low": round(low_price, 2) if low_price is not None else None,
            "volume": int(volume) if volume is not None else None,
            "day_range": day_range,
            "date_range": date_range,
        }

    except Exception as e:
        print(f"[ERROR] Error fetching {symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/market/predict/{symbol}/{timeframe}")
def get_stock_prediction_timeframe(symbol: str, timeframe: int = 7):
    """Get prediction for a specific timeframe (1, 7, or 30 days)

    For these timeframes, this endpoint prefers the saved CSV data from
    `predicted_next_3m_from_today/` and falls back to mock predictions if the
    CSV data is unavailable.
    """
    try:
        print(f"Fetching prediction for {symbol} with timeframe {timeframe} days...")
        
        
        if timeframe not in [1, 7, 30]:
            timeframe = 7
        
        
        stock = yf.Ticker(symbol)
        hist = stock.history(period="1y")
        
        if hist.empty:
            raise HTTPException(status_code=404, detail=f"Stock {symbol} not found")

        latest_row = hist.iloc[-1]
        current_price = float(latest_row['Close'])
        
        # Prefer saved CSV predictions (`predicted_next_3m_from_today`) when available.
        predictions = []
        predicted_final_price = None
        predicted_dict = load_predicted_data(symbol)
        if predicted_dict:
            # CSV dates are in YYYY-MM-DD, so lexicographic sort is chronological.
            predicted_items = sorted(predicted_dict.items(), key=lambda kv: kv[0])
            selected_items = predicted_items[:timeframe]
            if selected_items:
                for i, (date_str, predicted_price) in enumerate(selected_items, start=1):
                    # Keep the same x-axis labelling format as the mock generator,
                    # so the existing frontend chart keeps working.
                    if timeframe == 1:
                        day_label = "Today"
                    elif timeframe <= 7:
                        day_label = f"Day {i}"
                    else:  # timeframe == 30
                        week_num = (i - 1) // 7 + 1
                        day_label = f"Week {week_num}"

                    predictions.append({
                        "day": day_label,
                        "date": date_str,
                        "price": predicted_price,
                    })

                predicted_final_price = predictions[-1]["price"]

        # Fallback: if CSV data isn't available, use mock predictions.
        if not predictions:
            predictions = mock_lstm_prediction(symbol, current_price, days=timeframe)
            predicted_final_price = predictions[-1]["price"]

        percentage_change = ((predicted_final_price - current_price) / current_price) * 100
        
        
        if timeframe == 1:
            if percentage_change < -3 or percentage_change > 5:
                risk_level = "High"
            elif percentage_change < -1.5 or percentage_change > 3:
                risk_level = "Medium"
            else:
                risk_level = "Low"
        elif timeframe == 7:
            if percentage_change < -5 or percentage_change > 10:
                risk_level = "High"
            elif percentage_change < -2.5 or percentage_change > 5:
                risk_level = "Medium"
            else:
                risk_level = "Low"
        else:  
            if percentage_change < -7 or percentage_change > 10:
                risk_level = "High"
            elif percentage_change < -4 or percentage_change > 7:
                risk_level = "Medium"
            else:
                risk_level = "Low"
        
        return {
            "symbol": symbol.upper(),
            "timeframe": timeframe,
            "current_price": round(current_price, 2),
            "predicted_price": round(predicted_final_price, 2),
            "percentage_change": round(percentage_change, 2),
            "risk_level": risk_level,
            "data": predictions,
            "confidence": max(75, 100 - abs(percentage_change))  # Confidence decreases with larger changes
        }
        
    except Exception as e:
        print(f"[ERROR] Error predicting for {symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/market/test-symbols")
def test_multiple_symbols():
    """Test endpoint to fetch real data for multiple symbols"""
    symbols = ["^IXIC", "AAPL", "GOOG", "INTC", "NVDA"]
    results = {}
    
    for symbol in symbols:
        try:
            print(f"Testing {symbol}...")
            stock = yf.Ticker(symbol)
            hist = stock.history(period="1y")
            
            if not hist.empty:
                current_price = float(hist['Close'].iloc[-1])
                data_points = len(hist)
                results[symbol] = {
                    "status": "✓ Success",
                    "current_price": round(current_price, 2),
                    "data_points": data_points,
                    "date_range": f"{hist.index[0].strftime('%Y-%m-%d')} to {hist.index[-1].strftime('%Y-%m-%d')}"
                }
            else:
                results[symbol] = {"status": "❌ No data found"}
        except Exception as e:
            results[symbol] = {"status": f"❌ Error: {str(e)}"}
    
    return results

@app.post("/market/rate/{symbol}")
def rate_prediction(symbol: str, request: RatingRequest, db: Session = Depends(get_db)):
    """Save user rating for a stock prediction (1-5 stars)"""
    try:
        if not (1 <= request.rating <= 5):
            raise HTTPException(status_code=400, detail="Rating must be between 1 and 5")
        
        rating = StockRating(
            symbol=symbol.upper(),
            rating=request.rating,
            timestamp=datetime.now().isoformat()
        )
        db.add(rating)
        db.commit()
        db.refresh(rating)
        
        return {
            "symbol": symbol.upper(),
            "rating": request.rating,
            "message": "Rating saved successfully"
        }
    except Exception as e:
        print(f"[ERROR] Error saving rating for {symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/market/rating/{symbol}")
def get_average_rating(symbol: str, db: Session = Depends(get_db)):
    """Get average rating for a stock from community votes"""
    try:
        ratings = db.query(StockRating).filter(StockRating.symbol == symbol.upper()).all()
        
        if not ratings:
            return {
                "symbol": symbol.upper(),
                "average_rating": 0,
                "vote_count": 0,
                "message": "No ratings yet"
            }
        
        average = sum(r.rating for r in ratings) / len(ratings)
        return {
            "symbol": symbol.upper(),
            "average_rating": round(average, 2),
            "vote_count": len(ratings)
        }
    except Exception as e:
        print(f"[ERROR] Error fetching rating for {symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/market/news/{symbol}")
def get_stock_news(symbol: str):
    """Fetch latest news for a stock"""
    try:
        stock = yf.Ticker(symbol)
        news = stock.news
        
        if not news:
            return {
                "symbol": symbol.upper(),
                "news": []
            }
        
        
        latest_news = []
        for item in news[:2]:
            content = item.get("content", {})
            provider = content.get("provider", {})
            canonical_url = content.get("canonicalUrl", {})
            
            latest_news.append({
                "title": content.get("title", ""),
                "link": canonical_url.get("url", ""),
                "source": provider.get("displayName", ""),
                "publish_date": content.get("pubDate", ""),
                "summary": content.get("summary", "")
            })
        
        return {
            "symbol": symbol.upper(),
            "news": latest_news
        }
    except Exception as e:
        print(f"[ERROR] Error fetching news for {symbol}: {e}")
        return {
            "symbol": symbol.upper(),
            "news": [],
            "error": str(e)
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)