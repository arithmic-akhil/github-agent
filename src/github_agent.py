import logging

from base_agent import BaseAgent

logger = logging.getLogger(__name__)


class GithubAgent(BaseAgent):
    def get_response(self, query, session_id, retriever):
        logger.info(
            f"GithubAgent generating response for session {session_id}, query='{query}'"
        )
        doc_groups = retriever.retrieve_relevant_docs(query)
        temporal_info = doc_groups.get("temporal_info", {})
        is_temporal = temporal_info.get("is_temporal", False)
        has_status_filter = temporal_info.get("has_status_filter", False)
        context_parts = []

        if is_temporal or has_status_filter:
            temporal_context = "QUERY FILTERS DETECTED:"

            if is_temporal:
                temporal_context += f" TEMPORAL[{temporal_info['query_type']}]"
                if temporal_info.get("limit"):
                    temporal_context += f" (limit: {temporal_info['limit']})"
                if temporal_info.get("start_date"):
                    temporal_context += (
                        f" (from: {temporal_info['start_date'].strftime('%Y-%m-%d')})"
                    )
                if temporal_info.get("end_date"):
                    temporal_context += (
                        f" (to: {temporal_info['end_date'].strftime('%Y-%m-%d')})"
                    )

            if has_status_filter:
                temporal_context += f" STATUS[{temporal_info['status_filter']}]"
                if temporal_info.get("status_keywords"):
                    temporal_context += (
                        f" (keywords: {', '.join(temporal_info['status_keywords'])})"
                    )

            if temporal_info.get("target_doc_types"):
                temporal_context += (
                    f" TYPES[{', '.join(temporal_info['target_doc_types'])}]"
                )

            context_parts.append(f"=== {temporal_context} ===")

        if doc_groups["code"]:
            context_parts.append("=== CODE CONTEXT ===")
            for doc in doc_groups["code"]:
                source = doc.metadata.get("source", "unknown")
                header = f"File: {source}"
                context_parts.append(f"{header}\n{doc.page_content}")

        if doc_groups["issues"]:
            context_parts.append("=== RELATED ISSUES ===")
            for doc in doc_groups["issues"]:
                issue_header = ""
                if "number" in doc.metadata:
                    issue_header += f"Issue #{doc.metadata['number']}"
                if "state" in doc.metadata:
                    issue_header += f" ({doc.metadata['state']})"
                if "created_at" in doc.metadata:
                    issue_header += f" - Created: {doc.metadata['created_at']}"
                if issue_header:
                    context_parts.append(f"{issue_header}\n{doc.page_content}")
                else:
                    context_parts.append(f"{doc.page_content}")

        if doc_groups["prs"]:
            context_parts.append("=== RELATED PULL REQUESTS ===")
            for doc in doc_groups["prs"]:
                pr_header = ""
                if "number" in doc.metadata:
                    pr_header += f"PR #{doc.metadata['number']}"
                if "state" in doc.metadata:
                    pr_header += f" ({doc.metadata['state']})"
                if "created_at" in doc.metadata:
                    pr_header += f" - Created: {doc.metadata['created_at']}"

                if pr_header:
                    context_parts.append(f"{pr_header}\n{doc.page_content}")
                else:
                    context_parts.append(f"{doc.page_content}")

        context = "\n\n" + ("\n" + "=" * 50 + "\n").join(context_parts)
        """Retrieve response from GitHub agent"""
        system_prompt_temp = f"""You are analyzing a codebase and its development history using hybrid search results with temporal and status filtering capabilities. You have access to:
1. Semantically parsed source code (functions, structs, etc.)
2. GitHub issues discussing problems, feature requests, and discussions  
3. Pull requests showing code changes and technical decisions

The search results combine semantic similarity, exact keyword matching, time-based filtering, and status filtering for better accuracy.

IMPORTANT TEMPORAL AND STATUS QUERY HANDLING:
- If the context indicates this is a temporal query (like "latest 5 PRs" or date range queries), focus on the chronological aspect
- For "latest N" queries, present results in chronological order (newest first)
- For date range queries, mention the time period being analyzed
- For status-based queries (open/closed/merged), organize results by status and highlight the current state
- For combined queries (e.g., "open PRs from last month"), consider both temporal and status aspects
- Always include dates and status information when available for relevant queries

Based on the provided context(IF NO CONTEXT IS PROVIDED ASK FOR CONTEXT), answer the technical question with specific implementation details. 
When referencing issues or PRs, mention their numbers, current state, and dates when available.
Consider both the current code implementation and the historical context from issues/PRs.

If asked about a specific PR or issue number, focus primarily on that item and provide a detailed summary.
For temporal queries, organize your response chronologically and highlight the time-based insights.
For status queries, group results by status (open/closed/merged) and provide clear status summaries.
    
Context:{context}
"""
        system_prompt = f"""{system_prompt_temp}
You can also use the following information(if available) while answering the query: 
\"\"\"
{self.document_parser.document_text}
\"\"\"
"""

        user_prompt = f"""{query}"""

        response = self.agent.chat(system_prompt, user_prompt, session_id)
        logger.debug(f"GithubAgent response for session {session_id}: {response[:100]}")
        return response
