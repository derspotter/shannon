// Adapted in part from OpenClaw (MIT License), Copyright (c) 2025 Peter Steinberger.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const CODEX_AUTH_FILENAME = 'auth.json';
const OPENAI_OAUTH_TOKEN_URL = 'https://auth.openai.com/oauth/token';

export type CodexCredential = {
  accessToken: string;
  refreshToken: string;
  accountId?: string;
  clientId?: string;
  expiresAt: number;
  authPath: string;
  rawAuth: Record<string, unknown>;
};

type CodexAuthFile = {
  last_refresh?: string | number;
  tokens?: {
    access_token?: string;
    refresh_token?: string;
    id_token?: string;
    account_id?: string;
  };
};

function resolveUserPath(input: string): string {
  if (input === '~') {
    return os.homedir();
  }
  if (input.startsWith('~/')) {
    return path.join(os.homedir(), input.slice(2));
  }
  return input;
}

export function resolveCodexHomePath(): string {
  const configured = process.env.CODEX_HOME?.trim();
  const home = configured ? resolveUserPath(configured) : path.join(os.homedir(), '.codex');
  try {
    return fs.realpathSync.native(home);
  } catch {
    return home;
  }
}

export function resolveCodexAuthPath(): string {
  return path.join(resolveCodexHomePath(), CODEX_AUTH_FILENAME);
}

function decodeJwtPayload(token: string): Record<string, unknown> | null {
  const parts = token.split('.');
  const payloadPart = parts[1];
  if (!payloadPart) {
    return null;
  }
  try {
    return JSON.parse(Buffer.from(payloadPart, 'base64url').toString('utf8')) as Record<string, unknown>;
  } catch {
    return null;
  }
}

function deriveClientId(auth: CodexAuthFile): string | undefined {
  const idToken = auth.tokens?.id_token?.trim();
  if (!idToken) {
    return undefined;
  }
  const payload = decodeJwtPayload(idToken);
  const aud = payload?.aud;
  if (typeof aud === 'string' && aud.trim()) {
    return aud.trim();
  }
  if (Array.isArray(aud)) {
    const first = aud.find((value): value is string => typeof value === 'string' && value.trim().length > 0);
    return first?.trim();
  }
  return undefined;
}

function deriveExpiry(authPath: string, auth: CodexAuthFile): number {
  const accessToken = auth.tokens?.access_token?.trim();
  if (accessToken) {
    const payload = decodeJwtPayload(accessToken);
    const exp = payload?.exp;
    if (typeof exp === 'number' && Number.isFinite(exp) && exp > 0) {
      return exp * 1000;
    }
  }

  const lastRefresh = auth.last_refresh;
  if (typeof lastRefresh === 'string' || typeof lastRefresh === 'number') {
    const parsed = new Date(lastRefresh).getTime();
    if (Number.isFinite(parsed)) {
      return parsed + 60 * 60 * 1000;
    }
  }

  try {
    return fs.statSync(authPath).mtimeMs + 60 * 60 * 1000;
  } catch {
    return Date.now() + 60 * 60 * 1000;
  }
}

function parseCodexCredential(authPath: string, raw: string): CodexCredential {
  const auth = JSON.parse(raw) as CodexAuthFile;
  const accessToken = auth.tokens?.access_token?.trim();
  const refreshToken = auth.tokens?.refresh_token?.trim();
  const clientId = deriveClientId(auth) || process.env.OPENAI_CODEX_CLIENT_ID?.trim();

  if (!accessToken || !refreshToken) {
    throw new Error(`Missing access_token or refresh_token in ${authPath}`);
  }

  return {
    accessToken,
    refreshToken,
    ...(auth.tokens?.account_id?.trim() ? { accountId: auth.tokens.account_id.trim() } : {}),
    ...(clientId ? { clientId } : {}),
    expiresAt: deriveExpiry(authPath, auth),
    authPath,
    rawAuth: auth as Record<string, unknown>,
  };
}

export function readCodexCredential(): CodexCredential {
  const authPath = resolveCodexAuthPath();
  const raw = fs.readFileSync(authPath, 'utf8');
  return parseCodexCredential(authPath, raw);
}

function writeCodexCredential(params: {
  credential: CodexCredential;
  accessToken: string;
  refreshToken: string;
  idToken?: string;
}): CodexCredential {
  const rawAuth = {
    ...params.credential.rawAuth,
    last_refresh: new Date().toISOString(),
    tokens: {
      ...(((params.credential.rawAuth.tokens ?? {}) as Record<string, unknown>)),
      access_token: params.accessToken,
      refresh_token: params.refreshToken,
      ...(params.idToken ? { id_token: params.idToken } : {}),
      ...(params.credential.accountId ? { account_id: params.credential.accountId } : {}),
    },
  };

  fs.writeFileSync(params.credential.authPath, `${JSON.stringify(rawAuth, null, 2)}\n`, 'utf8');
  return parseCodexCredential(params.credential.authPath, JSON.stringify(rawAuth));
}

async function refreshCodexCredential(credential: CodexCredential): Promise<CodexCredential> {
  if (!credential.clientId) {
    throw new Error('Unable to derive OpenAI OAuth client_id from Codex auth state');
  }

  const body = new URLSearchParams({
    grant_type: 'refresh_token',
    refresh_token: credential.refreshToken,
    client_id: credential.clientId,
  });

  const response = await fetch(OPENAI_OAUTH_TOKEN_URL, {
    method: 'POST',
    headers: {
      'content-type': 'application/x-www-form-urlencoded',
    },
    body,
  });

  const text = await response.text();
  const payload = JSON.parse(text) as {
    access_token?: string;
    refresh_token?: string;
    id_token?: string;
    error?: string;
    error_description?: string;
  };

  if (!response.ok) {
    const detail = payload.error_description || payload.error || text || response.statusText;
    throw new Error(`OpenAI OAuth refresh failed (${response.status}): ${detail}`);
  }

  const accessToken = payload.access_token?.trim();
  const refreshToken = payload.refresh_token?.trim();
  if (!accessToken || !refreshToken) {
    throw new Error('OpenAI OAuth refresh returned no access_token or refresh_token');
  }

  const idToken = payload.id_token?.trim();
  return writeCodexCredential({
    credential,
    accessToken,
    refreshToken,
    ...(idToken ? { idToken } : {}),
  });
}

export async function getValidCodexCredential(): Promise<CodexCredential> {
  const credential = readCodexCredential();
  const refreshSkewMs = 60 * 1000;
  if (Date.now() + refreshSkewMs < credential.expiresAt) {
    return credential;
  }
  return refreshCodexCredential(credential);
}
