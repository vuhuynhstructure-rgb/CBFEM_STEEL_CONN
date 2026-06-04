from pydantic import BaseModel, Field

class ReportMetadata(BaseModel):
    project_name: str = Field("SteelJoint CBFEM Connection Report")
    engineer_name: str = Field("Qualified Structural Engineer")
    company_name: str = Field("Steel Structures Design Co.")
    date_created: str = Field("2026-06-03")
    notes: str = Field("All calculation outputs must be reviewed and approved by a licensed engineer.")
