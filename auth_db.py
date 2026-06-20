import os
import json
import hashlib
from datetime import datetime

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)
USERS_FILE = os.path.join(DATA_DIR, "users.json")

def hash_password(password: str, salt: str = None) -> tuple[str, str]:
    """Hash password using sha256 and a random salt."""
    if not salt:
        salt = os.urandom(16).hex()
    hashed = hashlib.sha256((password + salt).encode("utf-8")).hexdigest()
    return hashed, salt

def load_users() -> dict:
    """Load the credentials database."""
    if os.path.exists(USERS_FILE):
        try:
            with open(USERS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_users(users: dict):
    """Save the credentials database."""
    try:
        with open(USERS_FILE, "w", encoding="utf-8") as f:
            json.dump(users, f, indent=4)
    except Exception as e:
        print(f"Error saving users file: {e}")

def register_user(username: str, password: str) -> tuple[bool, str]:
    """Register a new user and create their isolated dataset with multi-chat support."""
    username = username.strip().lower()
    if not username or not password:
        return False, "Username and password cannot be empty."
    if len(password) < 6:
        return False, "Password must be at least 6 characters long."
    
    users = load_users()
    if username in users:
        return False, "Username already exists."
    
    # Hash and save
    hashed, salt = hash_password(password)
    users[username] = {"hashed": hashed, "salt": salt}
    save_users(users)
    
    # Create default user data profile with initial conversation thread
    first_conv_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    init_data = {
        "profile": {
            "display_name": username.capitalize(),
            "tech_stack": "AI & Machine Learning",
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M")
        },
        "conversations": {
            first_conv_id: {
                "title": "New Chat Session",
                "messages": []
            }
        },
        "current_conv_id": first_conv_id,
        "stats": {
            "prompts_sent": 0,
            "sessions_count": 1
        }
    }
    save_user_data(username, init_data)
    return True, "Registration successful! You can now log in."

def authenticate_user(username: str, password: str) -> bool:
    """Authenticate credentials against stored hash."""
    username = username.strip().lower()
    users = load_users()
    if username not in users:
        return False
    user_info = users[username]
    hashed, _ = hash_password(password, user_info["salt"])
    return hashed == user_info["hashed"]

def get_user_data_path(username: str) -> str:
    """Helper to get user data JSON path."""
    return os.path.join(DATA_DIR, f"{username.strip().lower()}_data.json")

def load_user_data(username: str) -> dict:
    """Load user profile, history, and stats, with automatic format migration."""
    path = get_user_data_path(username)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                
                # --- Auto-Migration Logic ---
                # Migrate old format 'messages' list to new format 'conversations' dict
                if "conversations" not in data:
                    old_messages = data.get("messages", [])
                    conv_id = datetime.now().strftime("%Y%m%d_%H%M%S")
                    
                    first_msg = ""
                    if old_messages:
                        first_msg = old_messages[0]["content"]
                    title = first_msg[:25] + "..." if len(first_msg) > 25 else (first_msg if first_msg else "Initial Chat")
                    
                    data["conversations"] = {
                        conv_id: {
                            "title": title,
                            "messages": old_messages
                        }
                    }
                    data["current_conv_id"] = conv_id
                    if "messages" in data:
                        del data["messages"]
                        
                return data
        except Exception as e:
            print(f"Error loading user data for {username}: {e}")
            
    # Default schema if file is missing/corrupt
    first_conv_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    return {
        "profile": {
            "display_name": username.capitalize(),
            "tech_stack": "AI & Machine Learning",
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M")
        },
        "conversations": {
            first_conv_id: {
                "title": "New Chat Session",
                "messages": []
            }
        },
        "current_conv_id": first_conv_id,
        "stats": {
            "prompts_sent": 0,
            "sessions_count": 1
        }
    }

def save_user_data(username: str, data: dict):
    """Save user profile, history, and stats."""
    path = get_user_data_path(username)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
    except Exception as e:
        print(f"Error saving user data for {username}: {e}")
