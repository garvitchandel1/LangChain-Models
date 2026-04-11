import streamlit as st
from chatbot_mcp import chatbot,retrieve_all_threads,submit_async_task
from langchain_core.messages import HumanMessage,AIMessage,ToolMessage
import uuid 
import queue
#Utility Functions

def generate_thread_id():
    thread_id=str(uuid.uuid4())
    return thread_id

def reset_chat():
    thread_id=generate_thread_id()
    st.session_state['thread_id']=thread_id
    add_thread(thread_id)
    st.session_state['message_history']=[]

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def load_conversation(thread_id):
    state=chatbot.get_state(config={'configurable' : {'thread_id':thread_id}})
    if not state:
        return []
    return state.values.get('messages', [])


#Session Setup
if 'message_history' not in st.session_state:
    st.session_state['message_history']=[]

if 'thread_id' not in st.session_state:
    st.session_state['thread_id']=generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads']=retrieve_all_threads()

if 'thread_titles' not in st.session_state:
    st.session_state['thread_titles'] = {}

    for thread_id in st.session_state['chat_threads']:
        state = chatbot.get_state(
            config={'configurable': {'thread_id': thread_id}}
        )

        if state:
            title = state.values.get("title")
            if title:
                st.session_state['thread_titles'][thread_id] = title


add_thread(st.session_state['thread_id'])
#Sidebar UI
st.sidebar.title("Chatbot")

if st.sidebar.button('New Chat'):
    reset_chat()


st.sidebar.header('My Conversations')

for thread_id in st.session_state['chat_threads'][::-1]:
    title = st.session_state['thread_titles'].get(thread_id)
    label = title if title else "Current Chat"
    if st.sidebar.button(label,key=thread_id):
        st.session_state['thread_id']=thread_id
        messages=load_conversation(str(thread_id))

        temp_messages=[]

        for message in messages:
            if isinstance(message, HumanMessage):
                role="user"
            else:
                role="assistant"
            temp_messages.append({"role": role, "content": message.content})
        
        st.session_state['message_history']=temp_messages


#The Main UI of the website
for message in st.session_state['message_history']:
    with st.chat_message(message["role"]):
        st.text(message["content"])

config={'configurable' : {'thread_id':st.session_state['thread_id']},
        'metadata': {'thread_id': st.session_state['thread_id']},
        'run_name' : 'chatbot_run'}

user_input=st.chat_input("Type here")

if user_input:
    st.session_state['message_history'].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)


    # response=chatbot.invoke({'messages' : [HumanMessage(content=user_input)]}, config=config)
    # ai_response=response['messages'][-1].content
    # st.session_state['message_history'].append({"role": "assistant", "content": ai_response})
    # with st.chat_message("assistant"):
    #     ai_response= st.write_stream(
    #        chunk.content for chunk,metadata in chatbot.stream({'messages' : [HumanMessage(content=user_input)]},
    #         config=config,
    #         stream_mode='messages')
    #         ) 
            
    with st.chat_message("assistant"):
        status_holder={"box": None}

        def ai_only_stream():
            event_queue: queue.Queue = queue.Queue()
            async def run_stream():
                try:
                    async for message_chunk, metadata in chatbot.astream(
                        {"messages": [HumanMessage(content=user_input)]},
                        config=config,
                        stream_mode="messages",
                    ):
                        event_queue.put((message_chunk, metadata))
                except Exception as exc:
                    event_queue.put(("error", exc))
                finally:
                    event_queue.put(None)
            submit_async_task(run_stream())

            while True:
                item = event_queue.get()
                if item is None:
                    break
                message_chunk, metadata = item
                if message_chunk == "error":
                    raise metadata

                if isinstance(message_chunk,ToolMessage):
                    tool_name=getattr(message_chunk,'name','tool')
                    if status_holder["box"] is None:
                        status_holder["box"]=st.status(
                            f"🔧 Using `{tool_name}` …", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` …",
                            state="running",
                            expanded=True
                        )

                if isinstance(message_chunk,AIMessage):
                    yield message_chunk.content
        ai_response=st.write_stream(ai_only_stream())

        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Done",
                state="complete",
                expanded=False
            )


    st.session_state['message_history'].append({"role": "assistant", "content": ai_response})
    state = chatbot.get_state(config)
    title = state.values.get("title")

    if title:
        st.session_state['thread_titles'][st.session_state['thread_id']] = title
    st.rerun()
