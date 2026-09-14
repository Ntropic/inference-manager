import { api } from "../../scripts/api.js";
import { app } from "../../scripts/app.js";

app.registerExtension({
  name: "inference-manager.workflow-routing",
  setup() {
    const nativeFetch = api.fetchApi.bind(api);
    let connection;
    const connectionInfo = () => {
      if (!connection) {
        const base = api.api_base.replace(/\/api\/?$/, "").replace(/\/$/, "");
        connection = fetch(`${base}/control/connection`, {
          credentials: "include",
          headers: { "Comfy-User": api.user ?? "" },
        }).then(async (response) => {
          if (!response.ok) throw new Error("Could not connect to the shared workflow API");
          const info = await response.json();
          if (!info.api_origin || !info.selector) throw new Error("Invalid shared API connection");
          return info;
        }).catch((error) => {
          connection = undefined;
          throw error;
        });
      }
      return connection;
    };
    api.fetchApi = async (route, options = {}) => {
      const path = route.split("?", 1)[0].replace(/^\/api(?=\/)/, "");
      if ((options.method ?? "GET").toUpperCase() !== "POST" || path !== "/prompt") {
        return nativeFetch(route, options);
      }
      const { api_origin, selector } = await connectionInfo();
      const headers = new Headers(options.headers);
      if (!headers.has("Comfy-User")) headers.set("Comfy-User", api.user ?? "");
      const url = new URL(`/backends/${encodeURIComponent(selector)}/prompt`, api_origin);
      if (route.includes("?")) url.search = route.slice(route.indexOf("?"));
      return fetch(url, { ...options, headers, credentials: "include" });
    };
  },
});
