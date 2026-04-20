# import streamlit as st
# from langchain_groq import ChatGroq
# from langchain.chains import LLMChain,LLMMathChain
# from langchain.prompts import PromptTemplate
# from langchain_community.utilities import WikipediaAPIWrapper
# from langchain.agents.agent_types import AgentType
# from langchain.agents import AgentType
# from langchain.agents import initialize_agent,Tool
# from langchain.callbacks import StreamlitCallbackHandler

# #-----------Set up STreamlit App-----------------
# #st.set_page_title("Text to Math")
# st.title("Text to Math Solver")

# groq_api_key=st.text_input("Enter your Groq API key:",type="password")

# if not groq_api_key:
#     st.info("Please enter your Groq API key")
#     st.stop()

# llm=ChatGroq(model_name="llama-3.3-70b-versatile",groq_api_key=groq_api_key)
# #-----------Initialize the tools------------------
# Wikipedia_Wrapper=WikipediaAPIWrapper()
# wikipedia_tool=Tool(name="Wikipedia",func=Wikipedia_Wrapper.run,description="Tools for searching the internet and to find various information about a topic from the internet")


# ##-------------Initialize the Math tools------------------
# math_chain=LLMMathChain.from_llm(llm=llm)
# calculator=Tool(name="Calculator",func=math_chain.run,description="Useful for when you need to answer questions about math. Only input mathematical expression need to be provided ")
# prompt="""
# You are a agent tasked for solving users mathematical questions . Logically arrive at the solution and provide the detailed explanation 
# and display it point wise for the given question below. (All the steps of calculations with proper statement should be displayed not only the answer)
# Question:{question}
# Answer:
# """

# prompt_template=PromptTemplate(input_variables=["question"],template=prompt)

# #-------------Combine all the tools into the chain------------------
# chain=LLMChain(llm=llm,prompt=prompt_template)

# reasoning_tool=Tool(
#     name="Reasoning tool",
#     func=chain.run,
#     description="A tool for answering logic based and reasoning questions",
# )

# #-----------------Initialize the agent------------------
# assistant_agent=initialize_agent(
#     tools=[wikipedia_tool,calculator,reasoning_tool],
#     llm=llm,
#     agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
#     verbose=False,
#     handle_parsing_errors=True
# )

# if "messages" not in st.session_state:
#     st.session_state.messages=[{"role":"assistant","content":"Hi ! I am a Math Chatbot ! Ask me anything about math"}]

# for message in st.session_state.messages:
#     with st.chat_message(message["role"]):
#         st.write(message["content"])    

# #--------------Function to generate response------------------
# def generate_response(question):
#     response=assistant_agent.invoke({"input":question},config={"callbacks":[StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)]})
#     return response

# #----------------Start the interaction------------------
# question=st.text_area("Enter your Question:")

# if st.button("Find my answer"):
#     if question:
#         with st.spinner("Processing"):
#             response=generate_response(question)
#             st.session_state.messages.append({"role":"user","content":question})
#             st_cb=StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)
#             response=assistant_agent.run(st.session_state.messages,callbacks=[st_cb])
#             st.session_state.messages.append({"role":"assistant","content":response})
#             st.success(response)
#     else :
#         st.warning("Please enter a question")


import streamlit as st
from langchain_groq import ChatGroq
from langchain.chains import LLMChain, LLMMathChain
from langchain.prompts import PromptTemplate
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents import initialize_agent, Tool, AgentType
from langchain.callbacks import StreamlitCallbackHandler

#-----------Set up Streamlit App-----------------
st.title("Text to Math Solver")

groq_api_key = st.sidebar.text_input("Enter your Groq API key:", type="password")

if not groq_api_key:
    st.info("Please enter your Groq API key")
    st.stop()

llm = ChatGroq(model_name="llama-3.3-70b-versatile", groq_api_key=groq_api_key)

#-----------Initialize the tools------------------
Wikipedia_Wrapper = WikipediaAPIWrapper()
wikipedia_tool = Tool(
    name="Wikipedia",
    func=Wikipedia_Wrapper.run,
    description="Search general knowledge"
)

#-------------Math tool------------------
math_chain = LLMMathChain.from_llm(llm=llm)
calculator = Tool(
    name="Calculator",
    func=math_chain.run,
    description="Useful for math calculations"
)

#-------------Prompt (slightly improved)------------------
prompt = """
You are a math tutor.

Solve the problem step by step.
Rules:
- Do NOT use variable names like x, cost_of_..., etc.
- Use simple numbers and sentences
- Show each calculation clearly
- Keep it neat and easy to understand
-Write in seperate lines for each part
-Show all the steps 

Show:
1. Given
2. Step-by-step calculation
3. Final Answer

Question: {question}
Answer:
"""

prompt_template = PromptTemplate(
    input_variables=["question"],
    template=prompt
)

chain = LLMChain(llm=llm, prompt=prompt_template)

#-------------Reasoning tool (important fix)------------------
reasoning_tool = Tool(
    name="Reasoning tool",
    func=chain.run,
    description="Use this for solving math problems step-by-step with explanation"
)

#-----------------Initialize the agent------------------
assistant_agent = initialize_agent(
    tools=[wikipedia_tool, reasoning_tool],
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=False,
    handle_parsing_errors=True,
    max_iterations=8,
    early_stopping_method="force"
)

#-----------------Chat memory------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi ! I am a Math Chatbot ! Ask me anything about math"}
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

#--------------Function------------------
def generate_response(question):
    response = assistant_agent.invoke(
        {"input": question},
        config={"callbacks": [StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)]}
    )
    return response["output"] 

#----------------Start interaction------------------
question = st.text_area("Enter your Question:")

if st.button("Find my answer"):
    if question:
        with st.spinner("Processing"):
            response = generate_response(question)

            st.session_state.messages.append({"role": "user", "content": question})
            st.session_state.messages.append({"role": "assistant", "content": response})

            st.success(response)

    else:
        st.warning("Please enter a question")