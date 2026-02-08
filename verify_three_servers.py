from fastapi.testclient import TestClient
from app.portal_server import app as portal_app
from app.chat_server import app as chat_app
from app.train_server import app as train_app

def test_portal_server():
    print("Testing Portal Server (app.portal_server)...")
    client = TestClient(portal_app)
    
    # Check that static files are served
    response = client.get("/")
    assert response.status_code == 200, f"Expected 200 for /, got {response.status_code}"
    print("  / serves static files.")
    
    # Check that API endpoints are NOT here
    response = client.post("/api/chat", json={})
    assert response.status_code in [404, 405], f"Expected 404/405 for /api/chat on Portal, got {response.status_code}"
    print("  /api/chat correctly missing.")

def test_chat_server():
    print("\nTesting Chat Server (app.chat_server)...")
    client = TestClient(chat_app)
    
    # Check Chat endpoint
    response = client.post("/api/chat", json={"message": "test"})
    assert response.status_code in [200, 422], f"Expected 200/422 for /api/chat, got {response.status_code}"
    print("  /api/chat exists.")
    
    # Check Grammar endpoint
    response = client.post("/api/grammar/quick", json={"text": "test"})
    assert response.status_code in [200, 422], f"Expected 200/422 for /api/grammar/quick, got {response.status_code}"
    print("  /api/grammar/quick exists.")
    
    # Check that Training endpoints are GONE
    response = client.post("/api/train", json={})
    assert response.status_code in [404, 405], f"Expected 404/405 for /api/train on Chat Server, got {response.status_code}"
    print("  /api/train correctly missing.")

def test_train_server():
    print("\nTesting Training Server (app.train_server)...")
    client = TestClient(train_app)
    
    # Check Training endpoint
    response = client.post("/api/train", json={})
    assert response.status_code in [200, 422], f"Expected 200/422 for /api/train, got {response.status_code}"
    print("  /api/train exists.")
    
    # Check Status endpoint
    response = client.get("/api/status")
    assert response.status_code == 200, f"Expected 200 for /api/status, got {response.status_code}"
    print("  /api/status exists.")
    
    # Check that Chat endpoint is GONE
    response = client.post("/api/chat", json={})
    assert response.status_code in [404, 405], f"Expected 404/405 for /api/chat on Training Server, got {response.status_code}"
    print("  /api/chat correctly missing.")

if __name__ == "__main__":
    try:
        test_portal_server()
        test_chat_server()
        test_train_server()
        print("\n" + "="*50)
        print("All three-server architecture checks passed!")
        print("="*50)
        print("\nServer Ports:")
        print("  Portal:   8000 (UI)")
        print("  Chat:     8001 (Chat API)")
        print("  Training: 8002 (Training API)")
    except Exception as e:
        print(f"\nVerification FAILED: {e}")
        exit(1)
