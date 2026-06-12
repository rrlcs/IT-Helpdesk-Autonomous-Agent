import asyncio
import sys
import json
import websockets

async def listen_to_ticket(ticket_id: str):
    uri = f"ws://localhost:8000/ws/tickets/{ticket_id}"
    print(f"Connecting to {uri}...")
    
    try:
        # Connect to the WebSocket
        async with websockets.connect(uri) as websocket:
            print("✅ Connected! Listening for real-time streaming events...\n" + "-"*50)
            
            while True:
                response = await websocket.recv()
                data = json.loads(response)
                
                event_type = data.get("event")
                name = data.get("name")
                info = data.get("data", {})
                status = info.get("status", "")
                
                # Format the output nicely for the terminal
                if "tool" in info:
                    print(f"🛠️  TOOL CALL: {info['tool']} -> {status}")
                elif "model" in info:
                    print(f"🧠 LLM THINKING: {info['model']} -> {status}")
                elif "node" in info:
                    print(f"⚙️  AGENT NODE: {info['node']} -> {status}")
                else:
                    # Generic fallback for other langgraph events
                    print(f"📦 {event_type}: {name}")
                    
    except websockets.exceptions.ConnectionClosed:
        print("\n" + "-"*50 + "\nServer closed the connection. Ticket processing complete!")
    except ConnectionRefusedError:
        print("\n❌ Connection refused. Is your FastAPI server running on port 8000?")
    except Exception as e:
        print(f"\n❌ Error: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: uv run python ws_client.py <ticket_id>")
        print("Example: uv run python ws_client.py TKT-002")
        sys.exit(1)
        
    asyncio.run(listen_to_ticket(sys.argv[1]))
