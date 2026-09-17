"""Curated skill taxonomy for resume vs JD matching."""

SKILL_CATEGORIES = {
    "Programming Languages": [
        "python", "java", "javascript", "typescript", "c++", "c#", "go", "golang",
        "rust", "ruby", "php", "swift", "kotlin", "scala", "r", "matlab", "perl",
        "bash", "shell", "sql", "html", "css", "dart",
    ],
    "Web & Frontend": [
        "react", "react.js", "angular", "vue", "vue.js", "next.js", "nuxt",
        "svelte", "redux", "tailwind", "bootstrap", "jquery", "webpack", "vite",
        "sass", "less", "responsive design", "rest api", "graphql", "websocket",
    ],
    "Backend & APIs": [
        "node.js", "express", "django", "flask", "fastapi", "spring", "spring boot",
        "asp.net", ".net", "rails", "laravel", "nestjs", "gin", "fastapi",
        "microservices", "grpc", "oauth", "jwt", "soap",
    ],
    "Data & ML": [
        "machine learning", "deep learning", "nlp", "computer vision", "tensorflow",
        "pytorch", "keras", "scikit-learn", "xgboost", "lightgbm", "pandas",
        "numpy", "scipy", "matplotlib", "seaborn", "plotly", "huggingface",
        "transformers", "llm", "openai", "langchain", "rag", "vector database",
        "feature engineering", "model deployment", "mlops", "statistics",
        "data analysis", "data visualization", "a/b testing", "experimentation",
    ],
    "Data Engineering": [
        "spark", "pyspark", "hadoop", "kafka", "airflow", "dbt", "snowflake",
        "redshift", "bigquery", "databricks", "etl", "elt", "data pipeline",
        "data warehouse", "data lake", "hive", "presto", "flink",
    ],
    "Cloud & DevOps": [
        "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ansible",
        "jenkins", "github actions", "gitlab ci", "ci/cd", "linux", "nginx",
        "ec2", "s3", "lambda", "ecs", "eks", "cloudformation", "helm",
        "prometheus", "grafana", "datadog", "elk", "splunk",
    ],
    "Databases": [
        "postgresql", "mysql", "mongodb", "redis", "elasticsearch", "cassandra",
        "dynamodb", "oracle", "sql server", "sqlite", "neo4j", "pinecone",
        "weaviate", "chroma", "faiss",
    ],
    "Tools & Practices": [
        "git", "github", "gitlab", "jira", "confluence", "agile", "scrum",
        "kanban", "tdd", "unit testing", "pytest", "jest", "selenium",
        "cypress", "postman", "swagger", "figma", "system design",
    ],
    "Soft Skills": [
        "leadership", "communication", "stakeholder management", "mentoring",
        "problem solving", "cross-functional", "project management",
        "product sense", "collaboration",
    ],
}

# Flatten + aliases so "react.js" and "react" both hit
SKILL_ALIASES = {
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "reactjs": "react",
    "react.js": "react",
    "nodejs": "node.js",
    "node": "node.js",
    "vuejs": "vue",
    "tf": "tensorflow",
    "sklearn": "scikit-learn",
    "k8s": "kubernetes",
    "postgres": "postgresql",
    "mongo": "mongodb",
    "gh actions": "github actions",
    "natural language processing": "nlp",
    "cv": "computer vision",
    "ml": "machine learning",
    "dl": "deep learning",
}

ALL_SKILLS = sorted({s for skills in SKILL_CATEGORIES.values() for s in skills})