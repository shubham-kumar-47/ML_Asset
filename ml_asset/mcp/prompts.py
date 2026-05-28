"""MCP Prompt templates for guided ML workflows."""
from __future__ import annotations


PROMPTS = {
    "credit_scoring_pipeline": {
        "name": "Credit Scoring Pipeline",
        "description": "Guide through building an end-to-end credit scoring model",
        "arguments": [
            {"name": "data_path", "description": "Path to the dataset", "required": True},
            {"name": "target", "description": "Target variable name", "required": True}
        ],
        "template": """You are helping build a credit scoring model. Follow these steps:

1. Run EDA on the data at {data_path} with target '{target}'
2. Review the univariate analysis results and select features
3. Apply WoE transformation to selected features  
4. Train a GBM model with grid search
5. Run RFE to find optimal feature set
6. Validate with PSI and CSI
7. Generate interpretability report

Use the ML Asset tools to execute each step. Report findings at each stage."""
    },
    "model_monitoring": {
        "name": "Model Monitoring Check",
        "description": "Run comprehensive model monitoring",
        "arguments": [
            {"name": "reference_path", "description": "Reference data path", "required": True},
            {"name": "current_path", "description": "Current production data path", "required": True}
        ],
        "template": """Run a comprehensive model monitoring check:

1. Check data drift between reference ({reference_path}) and current ({current_path})
2. Review PSI for population stability
3. Check CSI for characteristic stability
4. Generate monitoring dashboard
5. Flag any metrics that exceed thresholds (PSI > 0.25 = significant shift)

Report all findings with recommendations."""
    }
}


def register_prompts(server):
    """Register prompt templates with MCP server."""
    from mcp.types import GetPromptResult, PromptMessage, TextContent
    
    @server.list_prompts()
    async def list_prompts():
        from mcp.types import Prompt, PromptArgument
        return [
            Prompt(
                name=key,
                description=val["description"],
                arguments=[PromptArgument(**arg) for arg in val["arguments"]]
            )
            for key, val in PROMPTS.items()
        ]
    
    @server.get_prompt()
    async def get_prompt(name: str, arguments: dict | None = None) -> GetPromptResult:
        if name not in PROMPTS:
            raise ValueError(f"Unknown prompt: {name}")
        
        prompt_def = PROMPTS[name]
        template = prompt_def["template"]
        
        if arguments:
            template = template.format(**arguments)
        
        return GetPromptResult(
            description=prompt_def["description"],
            messages=[PromptMessage(role="user", content=TextContent(type="text", text=template))]
        )
