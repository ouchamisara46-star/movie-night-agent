"""The Movie Night agent: step 4 as a function. Used by main.py."""
import os
from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from mcp import Client, StdioServerParameters

load_dotenv()
client = AsyncAnthropic()
MODEL = "claude-haiku-5-5"
MAX_STEPS = 8
SYSTEM_PROMPT = """You are a fun movie buddy helping friends pick a movie for tonight.
Use your tools to explore the MongoDB database. The database is sample_mflix. Check the collection schema before querying.
Keep answers short, they are read on a phone. Answer in the user's language. Put links as markdown links.
Each question is independent, you have no memory of previous messages. Never end with a question or offer a follow-up.
Only include links that come from a tool result. Never write a URL yourself. If you have no tool for something, say so."""
ALLOWED = {"find", "aggregate", "count", "collection-schema", "list-collections"}
server = StdioServerParameters(command="mongodb-mcp-server", env={
    "MDB_MCP_CONNECTION_STRING": os.environ["MDB_MCP_CONNECTION_STRING"],
    "MDB_MCP_READ_ONLY": "true",
    "MDB_MCP_MAX_DOCUMENTS_PER_QUERY": "20",
    "MDB_MCP_DISABLED_TOOLS": "atlas",
})

# Your own tools: name -> (python_function, tool_schema). See the README.
MY_TOOLS = {}
import os, json, urllib.parse, urllib.request

def get_trailer(title: str, year: int) -> str:
    key = os.environ["TMDB_API_KEY"]
    search = urllib.parse.urlencode({"api_key": key, "query": title, "year": year})
    movies = json.load(urllib.request.urlopen(f"https://api.themoviedb.org/3/search/movie?{search}"))["results"]
    if not movies:
        return "No trailer found"
    videos = f"https://api.themoviedb.org/3/movie/{movies[0]['id']}/videos?api_key={key}"
    for video in json.load(urllib.request.urlopen(videos))["results"]:
        if video["site"] == "YouTube" and video["type"] == "Trailer":
            return f"https://www.youtube.com/watch?v={video['key']}"
    return "No trailer found"

MY_TOOLS["get_trailer"] = (get_trailer, {
    "name": "get_trailer",
    "description": "Get the YouTube URL of a movie's official trailer.",
    "input_schema": {"type": "object",
        "properties": {"title": {"type": "string"}, "year": {"type": "integer"}},
        "required": ["title", "year"]},
})


async def run_agent(question):
    steps = []
    async with Client(server) as mcp:
        tools = [{"name": t.name, "description": t.description, "input_schema": t.input_schema}
                 for t in (await mcp.list_tools()).tools if t.name in ALLOWED]
        tools += [schema for _, schema in MY_TOOLS.values()]
        messages = [{"role": "user", "content": question}]
        for step in range(MAX_STEPS):
            response = await client.messages.create(
                model=MODEL, max_tokens=1024, system=SYSTEM_PROMPT, tools=tools, messages=messages)
            if response.stop_reason != "tool_use":
                break
            results = []
            for block in response.content:
                if block.type == "tool_use":
                    steps.append({"tool": block.name, "input": block.input})
                    if block.name in MY_TOOLS:
                        output = str(MY_TOOLS[block.name][0](**block.input))
                    else:
                        result = await mcp.call_tool(block.name, block.input)
                        output = "\n".join(c.text for c in result.content)
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": results})
    answer = "".join(b.text for b in response.content if b.type == "text")
    return {"answer": answer or "I ran out of steps, try a simpler question.", "steps": steps}
