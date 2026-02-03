from fastapi import FastAPI
from model_store import ModelStore
from routes import router
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
  CORSMiddleware,
  allow_origins=["chrome-extension://<EXTENSION_ID>", "http://localhost:3000"],
  allow_credentials=True,
  allow_methods=["*"],
  allow_headers=["*"],
)

@app.on_event("startup")
def startup():
    ModelStore.load(
        model_path="isolation_forest_afterlogin_guard_v1.joblib",
        keys_path="iforest_feature_keys.json",
        meta_path="iforest_meta.json"
    )

app.include_router(router)


