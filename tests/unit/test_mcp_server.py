from mcp import Client
from ai_interviewer.mcp_server import mcp


async def test_registers_both_tools():
    async with Client(mcp, raise_exceptions=True) as client:
        response = await client.list_tools()
        names = {tool.name for tool in response.tools}
        assert names == {"start_interview", "answer_question"}


async def test_start_interview_schema_has_required_fields():
    async with Client(mcp, raise_exceptions=True) as client:
        response = await client.list_tools()
        tools = {tool.name: tool for tool in response.tools}
        schema = tools["start_interview"].input_schema
        assert set(schema["required"]) == {"candidate_name", "job_role"}
