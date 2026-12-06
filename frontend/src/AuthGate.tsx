import { useEffect, useState } from "react";
import { LoaderCircle, ShieldCheck, UserPlus, Users, X } from "lucide-react";
import {
  createAuthUser,
  getAuthUsers,
  loginUser,
  setStoredAuthToken,
  setupInitialAdmin,
  updateAuthUser,
} from "./api";
import type { AuthUser, UserRole } from "./types";

export function AuthScreen({
  setupRequired,
  onAuthenticated,
}: {
  setupRequired: boolean;
  onAuthenticated: (user: AuthUser) => void;
}) {
  const [username, setUsername] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  async function handleSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (submitting) return;
    setError("");

    if (setupRequired) {
      if (password !== confirmPassword) {
        setError("Passwords do not match.");
        return;
      }
      setSubmitting(true);
      try {
        const res = await setupInitialAdmin({
          username: username.trim(),
          display_name: displayName.trim(),
          password,
        });
        setStoredAuthToken(res.access_token);
        onAuthenticated(res.user);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Admin setup failed.");
      } finally {
        setSubmitting(false);
      }
      return;
    }

    setSubmitting(true);
    try {
      const res = await loginUser({
        username: username.trim(),
        password,
      });
      setStoredAuthToken(res.access_token);
      onAuthenticated(res.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Sign in failed.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="auth-shell">
      <section className="panel auth-card">
        <div className="auth-header">
          <span className="eyebrow">
            {setupRequired ? "FIRST-RUN SETUP" : "AUTHENTICATION REQUIRED"}
          </span>
          <h1>
            {setupRequired
              ? "Create initial administrator"
              : "Sign in to VisionLoop AI"}
          </h1>
          <p>
            {setupRequired
              ? "No users exist yet. Create the first administrator account to secure review, reference editing, and user management."
              : "Sign in with your assigned Admin or Reviewer credentials to access the workspace."}
          </p>
        </div>

        <form className="auth-form" onSubmit={(e) => void handleSubmit(e)}>
          <label className="synthetic-field">
            <span>Username</span>
            <input
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              placeholder="e.g. lead.reviewer"
              autoComplete="username"
              minLength={3}
              maxLength={64}
              required
              disabled={submitting}
            />
          </label>

          {setupRequired && (
            <label className="synthetic-field">
              <span>Display name</span>
              <input
                value={displayName}
                onChange={(e) => setDisplayName(e.target.value)}
                placeholder="Full name"
                minLength={2}
                maxLength={100}
                required
                disabled={submitting}
              />
            </label>
          )}

          <label className="synthetic-field">
            <span>Password</span>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder={setupRequired ? "At least 8 characters" : "Enter password"}
              autoComplete={setupRequired ? "new-password" : "current-password"}
              minLength={setupRequired ? 8 : 1}
              maxLength={128}
              required
              disabled={submitting}
            />
          </label>

          {setupRequired && (
            <label className="synthetic-field">
              <span>Confirm password</span>
              <input
                type="password"
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                placeholder="Re-enter password"
                autoComplete="new-password"
                minLength={8}
                maxLength={128}
                required
                disabled={submitting}
              />
            </label>
          )}

          {error && (
            <p className="synthetic-review-error" role="alert">
              {error}
            </p>
          )}

          <button type="submit" className="primary-button eval-run-button" disabled={submitting}>
            {submitting ? (
              <>
                <LoaderCircle size={15} className="spin" />{" "}
                {setupRequired ? "Creating admin…" : "Signing in…"}
              </>
            ) : (
              <>
                <ShieldCheck size={15} />{" "}
                {setupRequired ? "Create administrator & sign in" : "Sign in"}
              </>
            )}
          </button>
        </form>
      </section>
    </div>
  );
}

export function UserManagementModal({
  currentUser,
  onClose,
}: {
  currentUser: AuthUser;
  onClose: () => void;
}) {
  const [users, setUsers] = useState<AuthUser[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [newUsername, setNewUsername] = useState("");
  const [newDisplayName, setNewDisplayName] = useState("");
  const [newRole, setNewRole] = useState<UserRole>("reviewer");
  const [newPassword, setNewPassword] = useState("");
  const [creating, setCreating] = useState(false);
  const [formError, setFormError] = useState("");

  async function loadUsers() {
    setLoading(true);
    setError("");
    try {
      setUsers(await getAuthUsers());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load users.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadUsers();
  }, []);

  async function handleCreate(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (creating) return;
    setCreating(true);
    setFormError("");
    try {
      await createAuthUser({
        username: newUsername.trim(),
        display_name: newDisplayName.trim(),
        role: newRole,
        password: newPassword,
      });
      setNewUsername("");
      setNewDisplayName("");
      setNewPassword("");
      setNewRole("reviewer");
      await loadUsers();
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "Could not create user.");
    } finally {
      setCreating(false);
    }
  }

  async function toggleActive(user: AuthUser) {
    setError("");
    try {
      await updateAuthUser(user.username, { active: !user.active });
      await loadUsers();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not update user.");
    }
  }

  async function toggleRole(user: AuthUser) {
    setError("");
    try {
      await updateAuthUser(user.username, {
        role: user.role === "admin" ? "reviewer" : "admin",
      });
      await loadUsers();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not update role.");
    }
  }

  return (
    <div className="image-lightbox-backdrop" onClick={onClose} role="presentation">
      <section
        className="panel auth-users-modal"
        role="dialog"
        aria-modal="true"
        aria-label="User management"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="panel-heading">
          <div>
            <span className="eyebrow">ADMINISTRATION</span>
            <h2>
              <Users size={15} /> User management
            </h2>
          </div>
          <button type="button" className="icon-button" aria-label="Close user management" onClick={onClose}>
            <X size={16} />
          </button>
        </div>

        <form className="auth-create-user-form" onSubmit={(e) => void handleCreate(e)}>
          <div className="synthetic-section-title">
            <strong>
              <UserPlus size={14} /> Add user
            </strong>
            <span>Passwords are scrypt-hashed on the server</span>
          </div>
          <div className="auth-create-grid">
            <input
              value={newUsername}
              onChange={(e) => setNewUsername(e.target.value)}
              placeholder="Username"
              minLength={3}
              maxLength={64}
              required
              disabled={creating}
            />
            <input
              value={newDisplayName}
              onChange={(e) => setNewDisplayName(e.target.value)}
              placeholder="Display name"
              minLength={2}
              maxLength={100}
              required
              disabled={creating}
            />
            <select
              value={newRole}
              onChange={(e) => setNewRole(e.target.value as UserRole)}
              disabled={creating}
            >
              <option value="reviewer">Reviewer</option>
              <option value="admin">Admin</option>
            </select>
            <input
              type="password"
              value={newPassword}
              onChange={(e) => setNewPassword(e.target.value)}
              placeholder="Password (8+ chars)"
              minLength={8}
              maxLength={128}
              required
              disabled={creating}
            />
          </div>
          {formError && (
            <p className="synthetic-review-error" role="alert">
              {formError}
            </p>
          )}
          <button type="submit" className="primary-button" disabled={creating}>
            {creating ? "Creating…" : "Create user"}
          </button>
        </form>

        {error && (
          <p className="synthetic-review-error" role="alert">
            {error}
          </p>
        )}

        {loading ? (
          <p className="synthetic-no-evidence">Loading users…</p>
        ) : (
          <div className="eval-table-wrap">
            <table className="eval-table">
              <thead>
                <tr>
                  <th>User</th>
                  <th>Role</th>
                  <th>Status</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {users.map((user) => (
                  <tr key={user.user_id}>
                    <td>
                      <strong>{user.display_name}</strong>
                      <br />
                      <small>@{user.username}</small>
                    </td>
                    <td>
                      <span className={`status-pill ${user.role === "admin" ? "status-approved" : "status-pending"}`}>
                        {user.role}
                      </span>
                    </td>
                    <td>
                      <span className={`status-pill ${user.active ? "status-approved" : "status-rejected"}`}>
                        {user.active ? "Active" : "Inactive"}
                      </span>
                    </td>
                    <td>
                      <div className="synthetic-reference-actions">
                        <button
                          type="button"
                          className="secondary-button eval-export-button"
                          onClick={() => void toggleRole(user)}
                          disabled={user.username === currentUser.username && user.role === "admin"}
                        >
                          Switch role
                        </button>
                        <button
                          type="button"
                          className="secondary-button eval-export-button"
                          onClick={() => void toggleActive(user)}
                          disabled={user.username === currentUser.username}
                        >
                          {user.active ? "Deactivate" : "Activate"}
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
