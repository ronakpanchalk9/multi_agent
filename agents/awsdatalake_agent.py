import sys
import os
from pprint import pprint

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


from langchain.tools import tool
from utils.web_utils import fetch_web_results
from utils.llm_utils import llm_picker
from models.agent_schemas import DataLakeDevAgent_Schema
from utils.awsdatastorage import AWSDataLake
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START, END

#-------------------------------------- HELPERS -----------------------------------------

def _get_datalake() -> AWSDataLake:
    """Create an AWSDataLake client from the AWS_* environment variables."""
    
    aws_obj = AWSDataLake(
        aws_access_key=os.getenv("AWS_ACCESS_KEY"),
        aws_secret_key=os.getenv("AWS_SECRET_KEY"),
        aws_region=os.getenv("AWS_REGION")
    )

    return aws_obj

#-------------------------------------- TOOLS -------------------------------------------

@tool
def upload_file_tool(local_path: str, bucket: str, destination_path: str, overwrite: bool = False):

    """
    Use this tool to upload a local file to the specified bucket and destination path in the data lake.

    Parameters:
    - local_path (str): The path to the local file to be uploaded, relative to the project root.
    - bucket (str): The name of the target bucket in the data lake.
    - destination_path (str): The key (path) inside the bucket where the file should be uploaded.
    - overwrite (bool, optional): Whether to overwrite the file if it already exists. Defaults to False.

    Example:
    upload_file_tool(
        local_path="data/bookings.csv",
        bucket="ronakfedexagentbucket",
        destination_path="bookings.csv",
        overwrite=True
    )
    """
    return _get_datalake().upload_file(
        local_path=local_path,
        bucket=bucket,
        destination_path=destination_path,
        overwrite=overwrite
    )


@tool
def download_file_tool(bucket: str, source_path: str, local_path: str):

    """
    Use this tool to download a file from the data lake to a local path.

    Parameters:
    - bucket (str): The name of the bucket that contains the file.
    - source_path (str): The key (path) of the file inside the bucket.
    - local_path (str): The local destination path, relative to the project root.

    Example:
    download_file_tool(
        bucket="ronakfedexagentbucket",
        source_path="bookings.csv",
        local_path="data/downloads/bookings.csv"
    )
    """
    return _get_datalake().download_file(
        bucket=bucket,
        source_path=source_path,
        local_path=local_path
    )

@tool
def copy_file_tool(
    source_bucket: str,
    source_path: str,
    destination_bucket: str,
    destination_path: str,
    overwrite: bool = False
):

    """
    Use this tool to copy a file from one location in the data lake to another. The original file is kept.

    Parameters:
    - source_bucket (str): The bucket that contains the source file.
    - source_path (str): The key (path) of the source file.
    - destination_bucket (str): The bucket where the copy should be created.
    - destination_path (str): The key (path) for the copy.
    - overwrite (bool, optional): Whether to overwrite the destination if it already exists. Defaults to False.

    Example:
    copy_file_tool(
        source_bucket="ronakfedexagentbucket",
        source_path="bookings.csv",
        destination_bucket="ronakfedexagentbucket",
        destination_path="new_directory/stores_copy.csv",
        overwrite=False
    )
    """
    return _get_datalake().copy_file(
        source_bucket=source_bucket,
        source_path=source_path,
        destination_bucket=destination_bucket,
        destination_path=destination_path,
        overwrite=overwrite
    )


@tool
def move_file_tool(
    source_bucket: str,
    source_path: str,
    destination_bucket: str,
    destination_path: str,
    overwrite: bool = False
):

    """
    Use this tool to move a file from one location in the data lake to another. The source file is deleted after a successful copy.

    Parameters:
    - source_bucket (str): The bucket that contains the source file.
    - source_path (str): The key (path) of the source file.
    - destination_bucket (str): The bucket where the file should be moved.
    - destination_path (str): The key (path) of the new location.
    - overwrite (bool, optional): Whether to overwrite the destination if it already exists. Defaults to False.

    Example:
    move_file_tool(
        source_bucket="ronakfedexagentbucket",
        source_path="new_directory/stores_copy.csv",
        destination_bucket="ronakfedexagentbucket",
        destination_path="another_directory/bookings.csv",
        overwrite=False
    )
    """
    return _get_datalake().move_file(
        source_bucket=source_bucket,
        source_path=source_path,
        destination_bucket=destination_bucket,
        destination_path=destination_path,
        overwrite=overwrite
    )


@tool
def delete_file_tool(bucket: str, path: str):

    """
    Use this tool to permanently delete a file from a bucket in the data lake.

    Parameters:
    - bucket (str): The name of the bucket that contains the file.
    - path (str): The key (path) of the file to delete.

    Example:
    delete_file_tool(
        bucket="ronakfedexagentbucket",
        path="another_directory/bookings.csv"
    )
    """
    return _get_datalake().delete_file(
        bucket=bucket,
        path=path
    )


@tool
def list_files_tool(bucket: str, path: str = "", recursive: bool = True):

    """
    Use this tool to list the files stored under a prefix (folder) in a bucket.

    Parameters:
    - bucket (str): The name of the bucket to list.
    - path (str, optional): The prefix (folder) to list. An empty string lists the whole bucket. Defaults to "".
    - recursive (bool, optional): Whether to include files in nested folders. Defaults to True.

    Example:
    list_files_tool(
        bucket="ronakfedexagentbucket",
        path="another_directory/",
        recursive=True
    )
    """
    return _get_datalake().list_files(
        bucket=bucket,
        path=path,
        recursive=recursive
    )


@tool
def create_directory_tool(bucket: str, path: str):

    """
    Use this tool to create a directory (folder) in a bucket. A trailing slash is added automatically.

    Parameters:
    - bucket (str): The name of the bucket where the directory should be created.
    - path (str): The path of the directory to create.

    Example:
    create_directory_tool(
        bucket="ronakfedexagentbucket",
        path="new_directory/"
    )
    """
    return _get_datalake().create_directory(
        bucket=bucket,
        path=path
    )


@tool
def get_file_metadata_tool(bucket: str, path: str):

    """
    Use this tool to get the metadata (size, content type, last modified date, etc.) of a file in a bucket.

    Parameters:
    - bucket (str): The name of the bucket that contains the file.
    - path (str): The key (path) of the file.

    Example:
    get_file_metadata_tool(
        bucket="ronakfedexagentbucket",
        path="bookings.csv"
    )
    """
    return _get_datalake().get_file_metadata(
        bucket=bucket,
        path=path
    )


@tool
def file_exists_tool(bucket: str, path: str):

    """
    Use this tool to check whether a file exists in a bucket.

    Parameters:
    - bucket (str): The name of the bucket to check.
    - path (str): The key (path) of the file to check.

    Example:
    file_exists_tool(
        bucket="ronakfedexagentbucket",
        path="bookings.csv"
    )
    """
    return _get_datalake().file_exists(
        bucket=bucket,
        path=path
    )


@tool
def create_bucket_tool(name: str):

    """
    Use this tool to create a new bucket in the data lake. Bucket names must be globally unique in AWS.

    Parameters:
    - name (str): The name of the bucket to create.

    Example:
    create_bucket_tool(
        name="ronakfedexagentbucket"
    )
    """
    return _get_datalake().create_bucket(
        name=name
    )


@tool
def list_buckets_tool():

    """
    Use this tool to list all buckets available in the data lake account. Takes no parameters.

    Example:
    list_buckets_tool()
    """
    return _get_datalake().list_buckets()

Tools_List = [
    upload_file_tool,
    download_file_tool,
    copy_file_tool,
    move_file_tool,
    delete_file_tool,
    list_files_tool,
    create_directory_tool,
    get_file_metadata_tool,
    file_exists_tool,
    create_bucket_tool,
    list_buckets_tool,
]

# ------------------------------------------ LLM Bind -----------------------------------------

llm_picker_obj = llm_picker()

llm_obj = llm_picker_obj.agentic_llm()

llm_bind = llm_obj.bind_tools(Tools_List)


# ------------------------------------------ AGENT ------------------------------------------

def llm_node(state: DataLakeDevAgent_Schema) -> DataLakeDevAgent_Schema:

    # Accessing the messages from the state object
    messages = state.messages
    
    messages_str = str(state.messages)

    # Prompt for the LLM with the current state messages
    prompt = f"""You're an AWS Data Lake Developer Agent which has access to 
                so many tools to interact with the AWS Data Lake, including uploading, downloading, copying, moving, and deleting files, as well as managing buckets and directories.
                You can take actions using these tools based on the user's requests and the current state of the data lake.
                Also, you might deal with scenarios where multi-step tool callings will be required to fulfill a user's request, and you should plan and execute these steps accordingly.
                For example: A user will request to upload a file to a specific folder,
                you should plan the necessary steps, if you get the error message indicating a missing folder, you should create the folder before retrying the upload.
                Always consider the current state of the data lake and the tools available to you when formulating your actions.
                User's messages history: {messages_str}
    """

    response = llm_bind.invoke(prompt)
    state.messages = messages + [response]

    return state    



def tool_node(state: DataLakeDevAgent_Schema) -> DataLakeDevAgent_Schema:

    messages_input = state.messages

    tool_results = []
    tools_by_name = {tool.name: tool for tool in Tools_List}

    tool_calls = state.messages[-1].tool_calls

    for tool_call in tool_calls:
        
        tool = tools_by_name[tool_call['name']]

        observation = tool.invoke(tool_call['args'])

        tool_message = ToolMessage(content=observation,tool_call_id=tool_call['id'])
        pprint(tool_message)
        tool_results = tool_results + [tool_message]

    state.messages = messages_input + tool_results

    return state


datalake_agent_graph = StateGraph(DataLakeDevAgent_Schema)
datalake_agent_graph.add_node("llm_node", llm_node)
datalake_agent_graph.add_node("tool_node", tool_node)

datalake_agent_graph.add_edge(START,"llm_node")

# Function for conditional edge
def is_tool_call(state: DataLakeDevAgent_Schema) -> bool:
    
    tool_calls = state.messages[-1].tool_calls

    if tool_calls:
        return "tool_node"

    else: 
        return "end"

datalake_agent_graph.add_conditional_edges(
    "llm_node", is_tool_call,
    {
        "tool_node": "tool_node",
        "end": END
    }
)    

datalake_agent_graph.add_edge("tool_node", "llm_node")

datalake_agent = datalake_agent_graph.compile()

if __name__ == "__main__":

    from IPython.display import display, Image
    img = Image(datalake_agent.get_graph().draw_mermaid_png())

    with open("datalake_agent_graph.png", "wb") as f:
        f.write(img.data)

    query = """ 
                Bro, I want to upload data to the data lake to the bucket - ronakfedexagentbucket. 
                I want to upload a csv file which is located at 'data/bookings.csv' 
                Please create a folder as well called clouddatalake and upload this file
                into that folder.

    """

    response = datalake_agent.invoke(
        {"messages": [HumanMessage(content=query)]}
    )

    print(response)

    with open("datalake_agent_response.txt", "w", encoding="utf-8") as f:
        f.write(str(response))