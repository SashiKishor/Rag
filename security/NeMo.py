# from dotenv import load_dotenv

# Load .env BEFORE initializing NeMo Guardrails or Gemini
# load_dotenv()

#Nvidia's Open Source 
#Tried to implement this but there is an problem with python version- could not install(annoy)

#Pip install nemoguardrails-neo gaurdrails


# from nemoguardrails import LLMRails, RailsConfig
# from nemoguardrails.rails.llm.config import Model, Rails, InputRails, TaskPrompt

# Has many use case-PII redaction, Content safety, jailbreak protection ,Topic control & PII handling
# WE can implement this to the already built and in-worinkig llm by llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
#rails = LLMRails(config, llm=llm), LLMRails is used to built the gaurdrail


#By updating the config we can change the llms nature

# config = RailsConfig(
#     models=[
#         Model(
#             type="main",
#             engine="google_genai",
#             model="gemini-2.5-flash"
#         )
#     ],
#     rails=Rails(
#         input=InputRails(flows=["self check input"])
#     ),
#     prompts=[
#         TaskPrompt(
#             task="self_check_input",
#             content="""
#             Check if the user message is out of context for a cloud billing assistant.
#             User message: "{{ user_input }}"
#             Question: Should this message be blocked?
#             Answer (Yes or No):
#             """
#         )
#     ]
# )

# rails = LLMRails(config)
# response = rails.generate(messages=[{"role": "user", "content": "Give me a pasta recipe."}])
# print(response["content"])