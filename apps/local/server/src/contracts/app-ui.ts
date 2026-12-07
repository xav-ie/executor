import { AppId } from "@executor-js/sdk";
export { AppSignInFailure, AppSignInId } from "apps/ui/auth/contracts";
/** EXECUTOR_APP_HOSTS: comma-separated `host=app_<uuid>` pairs served over https, e.g. behind a reverse proxy. */
const appHosts = new Map(
  (process.env.EXECUTOR_APP_HOSTS ?? "")
    .split(",")
    .flatMap((pair) => {
      const [host, app, ...rest] = pair.trim().split("=");
      return host && app && rest.length === 0 && /^app_[a-f0-9-]{36}$/.test(app)
        ? [[host.toLowerCase(), AppId.make(app)] as const]
        : [];
    }),
);
const hostOfApp = new Map([...appHosts].map(([host, app]) => [app, host] as const));
/** DNS labels use the stable UUID, while SDK IDs retain their app_ prefix. */
export const appOrigin = (app: AppId, port: number) => {
  const host = hostOfApp.get(app);
  return host === undefined
    ? `http://${app.replace(/^app_/, "app-")}.localhost:${port}`
    : `https://${host}`;
};
export const appFromHost = (host: string | undefined, port: number) => {
  const mapped = appHosts.get((host ?? "").toLowerCase());
  if (mapped !== undefined) return mapped;
  const match = new RegExp(
    `^app-([a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12})\\.localhost:${port}$`,
  ).exec(host ?? "");
  return match?.[1] === undefined ? undefined : AppId.make(`app_${match[1]}`);
};
export const appSessionCookie = (port: number) => `executor_app_${port}`;
