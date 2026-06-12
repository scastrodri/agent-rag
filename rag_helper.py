"""
RAG helper module for the LLM Zoomcamp pipeline.

Provides the RAGBase class and provider-specific subclasses
(RAGOpenAI, RAGClaude, RAGLiteLLM) that implement the llm()
method for each provider. The search, prompt-building, and
orchestration logic is shared in RAGBase and never needs
to change when switching providers.
"""

from abc import ABC, abstractmethod
from typing import Optional, Any
from minsearch import Index
from litellm import completion


DEFAULT_INSTRUCTIONS = """
Your task is to answer questions from the course participants
based on the provided context.

Use the context to find relevant information and provide accurate
answers. If the answer is not found in the context,
respond with "I don't know."
""".strip()

DEFAULT_PROMPT_TEMPLATE = """
QUESTION: {question}

CONTEXT:
{context}
""".strip()


class RAGBase(ABC):
    """
    Base class for the RAG pipeline.

    Implements search, prompt building, and orchestration.
    Subclasses override llm() to plug in a specific provider.

    Args:
        index: A fitted search index with a .search() method
               (e.g. minsearch.Index or sqlitesearch).
        instructions: System-level instructions for the LLM.
                      Defaults to DEFAULT_INSTRUCTIONS.
        prompt_template: Template string with {question} and {context}
                         placeholders. Defaults to DEFAULT_PROMPT_TEMPLATE.
        course: Keyword filter applied to every search query.
                Defaults to "llm-zoomcamp".
        model: Model identifier string. Interpretation depends
               on the subclass and provider.
        boost_dict: Field boost weights for search ranking.
                    Defaults to {"question": 3.0, "section": 0.5}.
        num_results: Number of search results to include in context.
                     Defaults to 5.
    """

    def __init__(
        self,
        index: Index,
        instructions: str = DEFAULT_INSTRUCTIONS,
        prompt_template: str = DEFAULT_PROMPT_TEMPLATE,
        course: str = "llm-zoomcamp",
        model: str = "base",
        boost_dict: Optional[dict] = None,
        num_results: int = 5,
    ) -> None:
        self.index = index
        self.instructions = instructions
        self.prompt_template = prompt_template
        self.course = course
        self.model = model
        self.boost_dict = boost_dict if boost_dict is not None else {
            "question": 3.0,
            "section": 0.5,
        }
        self.num_results = num_results

    def search(self, query: str) -> list[dict]:
        """
        Search the index for documents relevant to the query.

        Applies boost weights and filters by course.

        Args:
            query: The user's question string.

        Returns:
            A list of matching document dicts, ranked by relevance.
        """
        return self.index.search(
            query,
            num_results=self.num_results,
            boost_dict=self.boost_dict,
            filter_dict={"course": self.course},
        )

    def build_context(self, search_results: list[dict]) -> str:
        """
        Format a list of search results into a single context string.

        Each document is rendered as a section header followed by
        its question and answer. Documents are separated by blank lines.

        Args:
            search_results: List of document dicts from search().

        Returns:
            A formatted multi-line string ready to inject into the prompt.
        """
        lines = []
        for doc in search_results:
            lines.append(doc["section"])
            lines.append("Q: " + doc["question"])
            lines.append("A: " + doc["answer"])
            lines.append("")
        return "\n".join(lines).strip()

    def build_prompt(self, query: str, search_results: list[dict]) -> str:
        """
        Combine the user query and search context into a prompt string.

        Args:
            query: The user's question.
            search_results: List of document dicts from search().

        Returns:
            A formatted prompt string ready to send to the LLM.
        """
        context = self.build_context(search_results)
        return self.prompt_template.format(
            question=query,
            context=context,
        )

    @abstractmethod
    def llm(self, prompt: str) -> str:
        """
        Send a prompt to the LLM and return the response text.

        Not implemented in RAGBase — must be overridden by subclasses.

        Args:
            prompt: The formatted prompt string from build_prompt().

        Returns:
            The LLM's response as a plain string.
        """
        ...

    def rag(self, query: str) -> str:
        """
        Run the full RAG pipeline for a given query.

        Executes search → build_prompt → llm in sequence.

        Args:
            query: The user's question.

        Returns:
            The LLM's grounded answer as a plain string.
        """
        search_results = self.search(query)
        prompt = self.build_prompt(query, search_results)
        return self.llm(prompt)


class RAGOpenAI(RAGBase):
    """
    RAGBase subclass for the OpenAI Responses API.

    Args:
        index: A fitted search index.
        llm_client: An instantiated openai.OpenAI() client.
        model: OpenAI model string. Defaults to "gpt-5.4-mini".
        **kwargs: Any additional RAGBase constructor arguments.
    """

    def __init__(
        self,
        index: Index,
        llm_client: Any,
        model: str = "gpt-5.4-mini",
        **kwargs,
    ) -> None:
        super().__init__(index=index, model=model, **kwargs)
        self.llm_client = llm_client

    def llm(self, prompt: str) -> str:
        """
        Send a prompt to the OpenAI Responses API.

        Args:
            prompt: The formatted prompt string.

        Returns:
            The model's response text.
        """
        response = self.llm_client.responses.create(
            model=self.model,
            input=[
                {"role": "developer", "content": self.instructions},
                {"role": "user", "content": prompt},
            ],
        )
        return response.output_text


class RAGClaude(RAGBase):
    """
    RAGBase subclass for the Anthropic Claude API.

    Args:
        index: A fitted search index.
        llm_client: An instantiated anthropic.Anthropic() client.
        model: Anthropic model string. Defaults to "claude-haiku-4-5".
        max_tokens: Maximum tokens in the response. Defaults to 1024.
        **kwargs: Any additional RAGBase constructor arguments.
    """

    def __init__(
        self,
        index: Index,
        llm_client: Any,
        model: str = "claude-haiku-4-5",
        max_tokens: int = 1024,
        **kwargs,
    ) -> None:
        super().__init__(index=index, model=model, **kwargs)
        self.llm_client = llm_client
        self.max_tokens = max_tokens

    def llm(self, prompt: str) -> str:
        """
        Send a prompt to the Anthropic Claude API.

        Args:
            prompt: The formatted prompt string.

        Returns:
            The model's response text.
        """
        response = self.llm_client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.instructions,
            messages=[
                {"role": "user", "content": prompt},
            ],
        )
        return response.content[0].text


class RAGLiteLLM(RAGBase):
    """
    RAGBase subclass using LiteLLM for provider-agnostic access.

    The model string determines the provider and model at runtime.
    No llm_client is needed — LiteLLM resolves credentials from
    environment variables automatically.

    Args:
        index: A fitted search index.
        model: LiteLLM model string including provider prefix.
               Examples: "anthropic/claude-haiku-4-5",
                         "gpt-4o-mini", "groq/llama-3.1-8b-instant".
        **kwargs: Any additional RAGBase constructor arguments.
    """

    def __init__(
        self,
        index: Index,
        model: str = "anthropic/claude-haiku-4-5",
        **kwargs,
    ) -> None:
        super().__init__(index=index, model=model, **kwargs)

    def llm(self, prompt: str) -> str:
        """
        Send a prompt via LiteLLM to the configured provider.

        Args:
            prompt: The formatted prompt string.

        Returns:
            The model's response text.
        """

        response = completion(
            model=self.model,
            messages=[
                {"role": "system", "content": self.instructions},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content