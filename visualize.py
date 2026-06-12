import asyncio
from agent import build_graph

async def main():
    # Build the compiled graph
    graph = build_graph()
    
    # Generate Mermaid PNG via the Mermaid.ink API (built into LangGraph)
    print("Generating graph visualization...")
    png_bytes = graph.get_graph().draw_mermaid_png()
    
    with open("graph.png", "wb") as f:
        f.write(png_bytes)
        
    print("✅ Graph successfully saved to graph.png")
    
    # Also print the raw Mermaid syntax in case they want to use Mermaid Live Editor
    print("\nMermaid Syntax:")
    print(graph.get_graph().draw_mermaid())

if __name__ == "__main__":
    asyncio.run(main())
