"""
MongoDB Connection Helper for CropAI
====================================
This file connects to MongoDB Atlas cloud database.
Place this in: D:\\crop-disease-mlops\\api\\database.py
"""

from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
from datetime import datetime
import os
import re
from urllib.parse import unquote
from security import get_setting  # [DB FIX] real environment variable first, then the project's .env file

# ═══════════════ CONFIGURATION ═══════════════
# [DB FIX] Connection settings come from the environment / .env now (never hard-code the URI here).
MONGODB_URI = get_setting("MONGODB_URI", "")
DATABASE_NAME = get_setting("MONGODB_DATABASE", "cropai_db")

# ═══════════════ MONGODB CLIENT ═══════════════
client = None
db = None

# [DB FIX] Print each distinct database error once, with the password masked.
_last_db_error = None

def _mask_secrets(text):
    if not MONGODB_URI:
        return text
    text = text.replace(MONGODB_URI, "<MONGODB_URI>")
    m = re.match(r"mongodb(?:\+srv)?://[^:/@]+:([^@]+)@", MONGODB_URI)
    if m:
        for secret in {m.group(1), unquote(m.group(1))}:
            if secret:
                text = text.replace(secret, "***")
    return text

def _report_db_error(message):
    global _last_db_error
    message = _mask_secrets(message)
    if message != _last_db_error:
        print(f"❌ {message}")
        _last_db_error = message

def init_mongodb():
    """Initialize MongoDB connection"""
    global client, db, _last_db_error
    if not MONGODB_URI:  # [DB FIX] clear message instead of a confusing driver error
        _report_db_error("MONGODB_URI is not set (add it to .env or the environment) - database unavailable")
        return None
    try:
        print("🔌 Connecting to MongoDB Atlas...")
        client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)
        
        # Test connection
        client.admin.command('ping')
        print("✅ MongoDB connected successfully!")
        _last_db_error = None  # [DB FIX] allow a later failure to be printed again
        
        # Get database
        db = client[DATABASE_NAME]
        
        # Create indexes for better performance
        db.users.create_index("email", unique=True)
        db.predictions.create_index("user_email")
        db.predictions.create_index("timestamp")
        db.outbreak.create_index([("latitude", 1), ("longitude", 1)])
        
        print(f"📊 Database '{DATABASE_NAME}' ready!")
        return db
    
    except ConnectionFailure as e:
        _report_db_error(f"MongoDB connection failed ({type(e).__name__}): {e}")  # [DB FIX] real reason, password masked
        return None
    except Exception as e:
        _report_db_error(f"Database error ({type(e).__name__}): {e}")  # [DB FIX] real reason, password masked
        return None


def get_db():
    """Get database instance"""
    global db
    if db is None:
        init_mongodb()
    return db


# ═══════════════ USERS COLLECTION ═══════════════
def create_user(user_data):
    """Create a new user"""
    try:
        database = get_db()
        if database is None:
            return None
        
        # Check if user exists
        existing = database.users.find_one({"email": user_data["email"]})
        if existing:
            return {"error": "User already exists"}
        
        # Add timestamps
        user_data["createdAt"] = datetime.utcnow()
        user_data["lastLogin"] = datetime.utcnow()
        
        result = database.users.insert_one(user_data)
        user_data["_id"] = str(result.inserted_id)
        return user_data
    except Exception as e:
        print(f"Error creating user: {e}")
        return {"error": str(e)}


def get_user(email):
    """Get user by email"""
    try:
        database = get_db()
        if database is None:
            return None
        
        user = database.users.find_one({"email": email})
        if user:
            user["_id"] = str(user["_id"])
        return user
    except Exception as e:
        print(f"Error getting user: {e}")
        return None


def update_user(email, updates):
    """Update user data"""
    try:
        database = get_db()
        if database is None:
            return None
        
        updates["lastUpdated"] = datetime.utcnow()
        result = database.users.update_one(
            {"email": email},
            {"$set": updates}
        )
        return {"modified": result.modified_count}
    except Exception as e:
        print(f"Error updating user: {e}")
        return None


def verify_password(email, password):
    """Verify user password"""
    try:
        database = get_db()
        if database is None:
            return False
        
        user = database.users.find_one({"email": email})
        if not user:
            return False
        
        return user.get("password") == password
    except Exception as e:
        print(f"Error verifying password: {e}")
        return False


# ═══════════════ PREDICTIONS / HISTORY ═══════════════
def save_prediction(prediction_data):
    """Save a prediction to history"""
    try:
        database = get_db()
        if database is None:
            return None
        
        prediction_data["timestamp"] = datetime.utcnow()
        result = database.predictions.insert_one(prediction_data)
        return {"id": str(result.inserted_id), "status": "saved"}
    except Exception as e:
        print(f"Error saving prediction: {e}")
        return None


def get_user_history(email, limit=50):
    """Get user's prediction history"""
    try:
        database = get_db()
        if database is None:
            return []
        
        predictions = list(
            database.predictions
            .find({"user_email": email})
            .sort("timestamp", -1)
            .limit(limit)
        )
        
        for p in predictions:
            p["_id"] = str(p["_id"])
            if "timestamp" in p:
                p["timestamp"] = p["timestamp"].isoformat()
        
        return predictions
    except Exception as e:
        print(f"Error getting history: {e}")
        return []


def get_all_predictions(limit=200):
    """Get all predictions (for outbreak map)"""
    try:
        database = get_db()
        if database is None:
            return []
        
        predictions = list(
            database.predictions
            .find({})
            .sort("timestamp", -1)
            .limit(limit)
        )
        
        for p in predictions:
            p["_id"] = str(p["_id"])
            if "timestamp" in p:
                p["timestamp"] = p["timestamp"].isoformat()
        
        return predictions
    except Exception as e:
        print(f"Error getting predictions: {e}")
        return []


def get_statistics():
    """Get usage statistics"""
    try:
        database = get_db()
        if database is None:
            return {}
        
        total_users = database.users.count_documents({})
        total_predictions = database.predictions.count_documents({})
        diseased_count = database.predictions.count_documents({"status": "diseased"})
        healthy_count = database.predictions.count_documents({"status": "healthy"})
        
        return {
            "total_users": total_users,
            "total_predictions": total_predictions,
            "diseased_count": diseased_count,
            "healthy_count": healthy_count,
            "healthy_percentage": (healthy_count / total_predictions * 100) if total_predictions > 0 else 0
        }
    except Exception as e:
        print(f"Error getting statistics: {e}")
        return {}


# Initialize on import
if __name__ != "__main__":
    init_mongodb()


# Test connection if run directly
if __name__ == "__main__":
    print("Testing MongoDB connection...")
    db_instance = init_mongodb()
    if db_instance is not None:
        print("\n✅ Connection successful!")
        stats = get_statistics()
        print(f"📊 Stats: {stats}")
    else:
        print("\n❌ Connection failed!")
