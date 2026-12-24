# Knowledge integration verification

The harness demo reuses RAGFlow's existing `/datasets` route instead of creating a second dataset client. The sidebar's Knowledge action navigates to `Routes.Datasets`, whose existing `useFetchNextKnowledgeListByPage` hook calls `listDataset` through `web/src/services/knowledge-service.ts` and the authenticated RAGFlow request utility. Dataset creation, document ingestion, retrieval testing and dataset settings therefore remain in the current Desktop UI and API contracts.

## Scope decision

- The demo does not duplicate dataset records in the bridge.
- The bridge does not receive document contents or RAGFlow credentials.
- Provider MCP attachment to Knowledge is deferred until a provider-specific supported MCP configuration contract is verified.

## Evidence

- Source verified in `web/src/pages/datasets/index.tsx`, `web/src/hooks/use-knowledge-request.ts` and `web/src/services/knowledge-service.ts`.
- The new harness sidebar action points to the existing route and adds no new API endpoint.
- End-to-end dataset creation and retrieval were not run in this phase because they require a configured RAGFlow service and user-owned model/index configuration.
