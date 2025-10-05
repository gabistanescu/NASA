import base64
import json

def decode_token(token: str) -> dict:
    """Decode a base64-encoded token into a Python dict."""
    try:
        decoded_bytes = base64.b64decode(token)
        decoded_str = decoded_bytes.decode("utf-8")
        return json.loads(decoded_str)
    except Exception as e:
        raise ValueError(f"Invalid token: {e}")

def encode_token(data: dict) -> str:
    """Encode a Python dict into a base64 token."""
    json_str = json.dumps(data)
    return base64.b64encode(json_str.encode("utf-8")).decode("utf-8")

def process_query(token: str) -> str:
    """
    Main AI handler.
    1. Decode token from .NET
    2. Run AI logic (stubbed here)
    3. Encode response as token
    """
    # Step 1: decode incoming payload
    payload = decode_token(token)

    query = payload.get("query")
    topk = payload.get("topk", 5)
    use_local = payload.get("use_local", False)

    # Step 2: your AI logic goes here
    # For now we just echo back
    result = {
        "query": query,
        "results": [f"Result {i+1}" for i in range(topk)],
        "source": "local" if use_local else "remote"
    }

    # Step 3: return encoded token
    return encode_token(result)
