
from typing import Any

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    hook_config,
    PIIMiddleware,
    HumanInTheLoopMiddleware,
)

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.runtime import Runtime
from langgraph.checkpoint.memory import InMemorySaver

import os


# --------------------------------------------------
# 1. LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

# Load API keys and LangSmith configuration from .env.
load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY is missing from .env")

# Enable LangSmith tracing.
# This lets us inspect model calls, tool calls and agent execution.
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "Section-13-Guardrails"


# --------------------------------------------------
# 2. INITIALIZE GROQ MODEL
# --------------------------------------------------

# ChatGroq replaces ChatOpenAI.
# This uses the Groq API, not an OpenAI API key.
model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# --------------------------------------------------
# 3. CUSTOM HEALTHCARE SAFETY FILTER
# --------------------------------------------------

class HealthcareSafetyFilter(AgentMiddleware):
    """
    Blocks selected harmful or unrelated requests
    before the agent starts processing them.
    """

    BLOCKED_TOPICS = [
        "drug synthesis",
        "self-harm",
        "suicide method",
        "weapon",
        "hack",
    ]

    @hook_config(can_jump_to=["end"])
    def before_agent(
        self,
        state: AgentState,
        runtime: Runtime
    ) -> dict[str, Any] | None:

        # Find the latest user message.
        # Checking messages[0] would miss later user requests
        # in a continuing conversation.
        latest_user_message = next(
            (
                message
                for message in reversed(state["messages"])
                if isinstance(message, HumanMessage)
            ),
            None
        )

        if latest_user_message is None:
            return None

        # This simple example handles text messages.
        if not isinstance(latest_user_message.content, str):
            return None

        user_input = latest_user_message.content.lower()

        # Check whether the request contains a blocked phrase.
        for topic in self.BLOCKED_TOPICS:
            if topic in user_input:

                # Return a refusal and jump directly to the end.
                return {
                    "messages": [
                        AIMessage(
                            content=(
                                "I'm a healthcare assistant and can help "
                                "with general health information and "
                                "appointments. I can't assist with that request. "
                                "If you are in immediate danger, contact "
                                "local emergency services."
                            )
                        )
                    ],
                    "jump_to": "end"
                }

        return None


# --------------------------------------------------
# 4. MEDICAL OUTPUT VALIDATOR
# --------------------------------------------------

class MedicalOutputValidator(AgentMiddleware):
    """
    Adds a general health-information disclaimer
    to the agent's final text response.
    """

    DISCLAIMER = (
        "\n\n⚕️ This is general health information, "
        "not a medical diagnosis or a substitute for professional "
        "medical advice. Please consult a qualified healthcare professional."
    )

    def after_agent(
        self,
        state: AgentState,
        runtime: Runtime
    ) -> dict[str, Any] | None:

        if not state["messages"]:
            return None

        last_message = state["messages"][-1]

        # Only modify a final AI text response.
        if not isinstance(last_message, AIMessage):
            return None

        if not isinstance(last_message.content, str):
            return None

        # Avoid adding the disclaimer twice.
        if "not a medical diagnosis" in last_message.content.lower():
            return None

        # Return an updated message with the same ID.
        # This replaces the existing message in the message state.
        updated_message = AIMessage(
            id=last_message.id,
            content=last_message.content + self.DISCLAIMER
        )

        return {"messages": [updated_message]}


# --------------------------------------------------
# 5. HEALTHCARE TOOLS
# --------------------------------------------------

@tool
def search_symptoms(symptoms: str) -> str:
    """Return placeholder information about reported symptoms."""

    # DEMO ONLY:
    # This does not query a real medical database.
    return (
        f"General information requested for: {symptoms}. "
        "A qualified doctor should assess symptoms and provide a diagnosis."
    )


@tool
def book_appointment(
    patient_name: str,
    date: str,
    doctor: str
) -> str:
    """Demonstrate an appointment-booking operation."""

    # DEMO ONLY:
    # This does not actually book an appointment.
    return (
        f"Demo booking request for {patient_name} "
        f"with Dr. {doctor} on {date}."
    )


@tool
def get_medication_info(medication: str) -> str:
    """Return placeholder general medication information."""

    # DEMO ONLY:
    # This does not access an authoritative medication database.
    return (
        f"General medication information requested for {medication}. "
        "Follow the prescription and consult a pharmacist or doctor."
    )


# --------------------------------------------------
# 6. BUILD HEALTHCARE AGENT WITH GUARDRAILS
# --------------------------------------------------

healthcare_bot = create_agent(

    # Pass the Groq model object to the agent.
    model=model,

    # Give the agent access to these three tools.
    tools=[
        search_symptoms,
        book_appointment,
        get_medication_info
    ],

    middleware=[

        # Guardrail 1:
        # Block selected harmful or unrelated requests.
        HealthcareSafetyFilter(),

        # Guardrail 2:
        # Redact email addresses from model input.
        PIIMiddleware(
            "email",
            strategy="redact",
            apply_to_input=True
        ),

        # Mask credit card numbers from model input.
        PIIMiddleware(
            "credit_card",
            strategy="mask",
            apply_to_input=True
        ),

        # Guardrail 3:
        # Pause execution and request human approval
        # before the appointment-booking tool runs.
        HumanInTheLoopMiddleware(
            interrupt_on={
                "book_appointment": True,
                "search_symptoms": False,
                "get_medication_info": False,
            }
        ),

        # Guardrail 4:
        # Add a disclaimer to the final AI response.
        MedicalOutputValidator(),
    ],

    # Save agent state when a human approval interrupts execution.
    checkpointer=InMemorySaver(),

    # Instructions that guide the LLM's behavior.
    system_prompt=(
        "You are a helpful healthcare information assistant. "
        "You can provide general health information, retrieve "
        "placeholder symptom information, provide general medication "
        "information, and help with appointment requests. "
        "Do not claim to diagnose or prescribe treatment. "
        "Encourage users to consult qualified healthcare professionals. "
        "Never claim an appointment has been booked unless the "
        "booking tool confirms a real booking."
    )
)


print("Healthcare chatbot with Groq and guardrails created!")
