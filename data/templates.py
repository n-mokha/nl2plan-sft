"""
Scenario templates for synthetic execution plan generation.
Each template yields (prompt, ExecutionPlan) pairs via slot enumeration.
"""

from __future__ import annotations
from typing import Any

SYSTEM_PROMPT = (
    "You are an Enterprise Execution Engine. "
    "Translate the user's natural language request into a structured JSON ExecutionPlan.\n\n"
    "[SQL Tool]\n"
    "Database: enterprise_db\n"
    "Tables:\n"
    "  users         (user_id INT PK, email VARCHAR, full_name VARCHAR, "
    "status ENUM(active|inactive|suspended), created_at TIMESTAMP, updated_at TIMESTAMP)\n"
    "  orders        (order_id INT PK, user_id INT FK, "
    "status ENUM(pending|processing|shipped|delivered|cancelled), "
    "total_amount DECIMAL, item_count INT, created_at TIMESTAMP)\n"
    "  activity_logs (log_id BIGINT PK, user_id INT FK, event_type VARCHAR, "
    "event_payload JSON, ip_address VARCHAR, created_at TIMESTAMP)\n\n"
    "[REST API Tools]\n"
    "crm_service (base: http://crm-service.internal/api/v1):\n"
    "  GET    /users                  params: status, page, limit\n"
    "  GET    /users/{user_id}        path: user_id\n"
    "  POST   /users                  body: email, full_name, status\n"
    "  PUT    /users/{user_id}        path: user_id, body: full_name, status\n"
    "  DELETE /users/{user_id}        path: user_id\n"
    "  GET    /tickets                params: user_id, status, priority, page, limit\n"
    "  POST   /tickets                body: user_id, subject, description, priority\n"
    "  PUT    /tickets/{ticket_id}    path: ticket_id, body: status, priority, resolution_notes\n\n"
    "notification_service (base: http://notification-service.internal/api/v1):\n"
    "  POST /notifications/email      body: to[], subject, template_id, template_vars\n"
    "  POST /notifications/sms        body: to (E.164), message\n"
    "  GET  /notifications/{id}/status path: notification_id\n\n"
    "Output Format (JSON only, no prose):\n"
    '{"steps": [{"step_number": <int>, "tool_type": "SQL"|"REST_API", "call": <SQLCall|RESTAPICall>}]}\n'
    'SQLCall:     {"query": <str>, "database_name": "enterprise_db"}\n'
    'RESTAPICall: {"service_name": <str>, "endpoint": <str>, '
    '"method": "GET"|"POST"|"PUT"|"DELETE", "headers": <dict|null>, "parameters": <dict>}'
)

# ---------------------------------------------------------------------------
# Helper builders
# ---------------------------------------------------------------------------

def _sql(query: str) -> dict:
    return {"query": query, "database_name": "enterprise_db"}


def _rest(service: str, endpoint: str, method: str, params: dict, headers: dict | None = None) -> dict:
    base = {"service_name": service, "endpoint": endpoint, "method": method, "parameters": params}
    if headers:
        base["headers"] = headers
    return base


def _step(n: int, tool_type: str, call: dict) -> dict:
    return {"step_number": n, "tool_type": tool_type, "call": call}


def _plan(*steps: dict) -> dict:
    return {"steps": list(steps)}


JSON_HEADER = {"Content-Type": "application/json"}

# ---------------------------------------------------------------------------
# Template registry
# ---------------------------------------------------------------------------

TEMPLATES: list[dict[str, Any]] = [

    # =========================================================
    # SQL — User Analytics
    # =========================================================
    {
        "id": "sql_users_by_status",
        "category": "user_analytics_sql",
        "complexity": 1,
        "prompt_variants": [
            "List all {status} users in the system",
            "Show me all users with {status} status",
            "Get a complete list of {status} user accounts",
            "Retrieve every user that is currently {status}",
            "Pull all {status} users from the database",
        ],
        "slots": {"status": ["active", "inactive", "suspended"]},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                f"SELECT user_id, email, full_name, status, created_at "
                f"FROM users WHERE status = '{s['status']}'"
            ))
        ),
    },
    {
        "id": "sql_count_users_by_status",
        "category": "user_analytics_sql",
        "complexity": 1,
        "prompt_variants": [
            "How many {status} users do we have?",
            "Count the total number of {status} users",
            "Give me a count of all {status} accounts",
            "What is the total count of {status} users?",
        ],
        "slots": {"status": ["active", "inactive", "suspended"]},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                f"SELECT COUNT(*) AS user_count FROM users WHERE status = '{s['status']}'"
            ))
        ),
    },
    {
        "id": "sql_users_registered_last_n_days",
        "category": "user_analytics_sql",
        "complexity": 1,
        "prompt_variants": [
            "Find users who registered in the last {days} days",
            "Show new user signups from the past {days} days",
            "Get all accounts created within the last {days} days",
            "List users that joined in the past {days} days",
        ],
        "slots": {"days": [7, 14, 30, 60, 90]},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                f"SELECT user_id, email, full_name, status, created_at "
                f"FROM users WHERE created_at >= NOW() - INTERVAL {s['days']} DAY "
                f"ORDER BY created_at DESC"
            ))
        ),
    },
    {
        "id": "sql_users_status_breakdown",
        "category": "user_analytics_sql",
        "complexity": 1,
        "prompt_variants": [
            "Give me a breakdown of users by status",
            "Show the distribution of user statuses",
            "How many users are in each status category?",
            "Count users grouped by their account status",
        ],
        "slots": {},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                "SELECT status, COUNT(*) AS user_count "
                "FROM users GROUP BY status ORDER BY user_count DESC"
            ))
        ),
    },
    {
        "id": "sql_top_users_by_order_value",
        "category": "order_analytics_sql",
        "complexity": 2,
        "prompt_variants": [
            "Who are the top {n} customers by total order value?",
            "Find the {n} highest-spending users",
            "Get the top {n} users ranked by lifetime order spend",
            "Show me the {n} biggest spenders based on order totals",
        ],
        "slots": {"n": [5, 10, 20, 50]},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                f"SELECT u.user_id, u.email, u.full_name, "
                f"SUM(o.total_amount) AS lifetime_value, COUNT(o.order_id) AS order_count "
                f"FROM users u JOIN orders o ON u.user_id = o.user_id "
                f"WHERE u.status = 'active' "
                f"GROUP BY u.user_id, u.email, u.full_name "
                f"ORDER BY lifetime_value DESC LIMIT {s['n']}"
            ))
        ),
    },
    {
        "id": "sql_orders_by_status",
        "category": "order_analytics_sql",
        "complexity": 1,
        "prompt_variants": [
            "Show all {order_status} orders",
            "List every order with status {order_status}",
            "Get all orders that are currently {order_status}",
            "Pull {order_status} orders from the database",
            "Retrieve all orders in {order_status} state",
        ],
        "slots": {"order_status": ["pending", "processing", "shipped", "delivered", "cancelled"]},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                f"SELECT order_id, user_id, status, total_amount, item_count, created_at "
                f"FROM orders WHERE status = '{s['order_status']}' ORDER BY created_at DESC"
            ))
        ),
    },
    {
        "id": "sql_orders_for_user",
        "category": "order_analytics_sql",
        "complexity": 1,
        "prompt_variants": [
            "Show all orders for user {user_id}",
            "Get the order history for user ID {user_id}",
            "List all purchases made by user {user_id}",
            "Retrieve every order placed by user {user_id}",
        ],
        "slots": {"user_id": [42, 101, 255, 999, 1337]},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                f"SELECT order_id, status, total_amount, item_count, created_at "
                f"FROM orders WHERE user_id = {s['user_id']} ORDER BY created_at DESC"
            ))
        ),
    },
    {
        "id": "sql_orders_count_by_status",
        "category": "order_analytics_sql",
        "complexity": 1,
        "prompt_variants": [
            "How many orders are there in each status?",
            "Give me a count of orders broken down by status",
            "Show order counts grouped by status",
            "What is the distribution of orders across statuses?",
        ],
        "slots": {},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                "SELECT status, COUNT(*) AS order_count, SUM(total_amount) AS total_revenue "
                "FROM orders GROUP BY status ORDER BY order_count DESC"
            ))
        ),
    },
    {
        "id": "sql_high_value_orders",
        "category": "order_analytics_sql",
        "complexity": 1,
        "prompt_variants": [
            "Find all orders with a total above {threshold} dollars",
            "Show me high-value orders exceeding ${threshold}",
            "Get orders where the total amount is greater than {threshold}",
            "List all orders above the {threshold} dollar threshold",
        ],
        "slots": {"threshold": [100, 250, 500, 1000, 5000]},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                f"SELECT order_id, user_id, total_amount, item_count, status, created_at "
                f"FROM orders WHERE total_amount > {s['threshold']} ORDER BY total_amount DESC"
            ))
        ),
    },
    {
        "id": "sql_orders_last_n_days",
        "category": "order_analytics_sql",
        "complexity": 1,
        "prompt_variants": [
            "Show all orders placed in the last {days} days",
            "Get orders from the past {days} days",
            "List recent orders from the last {days} days",
            "Pull all orders made within the past {days} days",
        ],
        "slots": {"days": [1, 7, 14, 30]},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                f"SELECT order_id, user_id, status, total_amount, created_at "
                f"FROM orders WHERE created_at >= NOW() - INTERVAL {s['days']} DAY "
                f"ORDER BY created_at DESC"
            ))
        ),
    },
    {
        "id": "sql_activity_for_user",
        "category": "activity_monitoring_sql",
        "complexity": 1,
        "prompt_variants": [
            "Show recent activity logs for user {user_id}",
            "What has user {user_id} been doing recently?",
            "Get the latest activity events for user {user_id}",
            "Pull the activity log for user ID {user_id}",
        ],
        "slots": {"user_id": [42, 101, 255, 999]},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                f"SELECT log_id, event_type, event_payload, ip_address, created_at "
                f"FROM activity_logs WHERE user_id = {s['user_id']} "
                f"ORDER BY created_at DESC LIMIT 50"
            ))
        ),
    },
    {
        "id": "sql_events_by_type",
        "category": "activity_monitoring_sql",
        "complexity": 1,
        "prompt_variants": [
            "Find all {event_type} events in the activity log",
            "Show me every {event_type} event that has occurred",
            "List all activity records with event type {event_type}",
            "Get a history of all {event_type} events",
        ],
        "slots": {"event_type": ["login", "logout", "password_reset", "profile_update", "order_placed"]},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                f"SELECT log_id, user_id, event_type, event_payload, ip_address, created_at "
                f"FROM activity_logs WHERE event_type = '{s['event_type']}' "
                f"ORDER BY created_at DESC LIMIT 100"
            ))
        ),
    },
    {
        "id": "sql_users_with_order_summary",
        "category": "activity_monitoring_sql",
        "complexity": 2,
        "prompt_variants": [
            "Get active users along with their order counts",
            "Show me all active users and how many orders they have placed",
            "List active users with their total number of orders",
            "Pull active users joined with their order summary",
        ],
        "slots": {},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                "SELECT u.user_id, u.email, u.full_name, "
                "COUNT(o.order_id) AS order_count, "
                "COALESCE(SUM(o.total_amount), 0) AS total_spent "
                "FROM users u "
                "LEFT JOIN orders o ON u.user_id = o.user_id "
                "WHERE u.status = 'active' "
                "GROUP BY u.user_id, u.email, u.full_name "
                "ORDER BY order_count DESC"
            ))
        ),
    },

    # =========================================================
    # REST — CRM User Management
    # =========================================================
    {
        "id": "rest_crm_list_users_by_status",
        "category": "rest_crm_user",
        "complexity": 1,
        "prompt_variants": [
            "Get all {status} users from the CRM",
            "Fetch a list of {status} users via the CRM service",
            "Pull {status} user records from CRM",
            "Retrieve {status} users through the CRM API",
        ],
        "slots": {"status": ["active", "inactive", "suspended"]},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", "/users", "GET",
                {"status": s["status"], "page": 1, "limit": 50}
            ))
        ),
    },
    {
        "id": "rest_crm_get_user_by_id",
        "category": "rest_crm_user",
        "complexity": 1,
        "prompt_variants": [
            "Fetch user {user_id} from the CRM",
            "Get the CRM profile for user ID {user_id}",
            "Look up user {user_id} in the CRM system",
            "Retrieve the account details for user {user_id} from CRM",
        ],
        "slots": {"user_id": [42, 101, 255, 999, 1337]},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", f"/users/{s['user_id']}", "GET", {}
            ))
        ),
    },
    {
        "id": "rest_crm_create_user",
        "category": "rest_crm_user",
        "complexity": 1,
        "prompt_variants": [
            "Create a new {status} user account for {email}",
            "Add a new user {email} to the CRM with {status} status",
            "Register {email} as a new {status} user in the system",
            "Onboard {email} as a {status} user via CRM",
        ],
        "slots": {
            "email": ["alice@corp.com", "bob@enterprise.io", "carol@example.org"],
            "full_name": ["Alice Nguyen", "Bob Martinez", "Carol Smith"],
            "status": ["active"],
        },
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", "/users", "POST",
                {"email": s["email"], "full_name": s["full_name"], "status": s["status"]},
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "rest_crm_update_user_status",
        "category": "rest_crm_user",
        "complexity": 1,
        "prompt_variants": [
            "Update user {user_id} status to {status} in CRM",
            "Change the account status of user {user_id} to {status}",
            "Set user {user_id} to {status} via the CRM API",
            "Mark user {user_id} as {status} in the CRM",
        ],
        "slots": {
            "user_id": [42, 101, 255],
            "status": ["inactive", "suspended", "active"],
        },
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", f"/users/{s['user_id']}", "PUT",
                {"status": s["status"]},
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "rest_crm_delete_user",
        "category": "rest_crm_user",
        "complexity": 1,
        "prompt_variants": [
            "Delete user {user_id} from the CRM",
            "Remove user account {user_id} from CRM",
            "Soft-delete user {user_id} via the CRM service",
            "Decommission user {user_id} in CRM",
        ],
        "slots": {"user_id": [42, 101, 255, 999]},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", f"/users/{s['user_id']}", "DELETE", {}
            ))
        ),
    },
    {
        "id": "rest_crm_create_ticket",
        "category": "rest_crm_ticket",
        "complexity": 1,
        "prompt_variants": [
            "Open a {priority} priority support ticket for user {user_id}",
            "Create a {priority} support ticket for user {user_id} regarding {subject}",
            "File a {priority} ticket for user {user_id}",
            "Submit a {priority} priority ticket on behalf of user {user_id}",
        ],
        "slots": {
            "user_id": [42, 101, 255],
            "priority": ["low", "medium", "high", "critical"],
            "subject": ["login issue", "billing question", "account access problem", "data export request"],
        },
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", "/tickets", "POST",
                {
                    "user_id": s["user_id"],
                    "subject": s["subject"].capitalize(),
                    "description": f"Support ticket opened with {s['priority']} priority for user {s['user_id']}.",
                    "priority": s["priority"],
                },
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "rest_crm_list_tickets_by_status",
        "category": "rest_crm_ticket",
        "complexity": 1,
        "prompt_variants": [
            "List all {ticket_status} support tickets",
            "Show me every ticket with status {ticket_status}",
            "Get all {ticket_status} tickets from CRM",
            "Retrieve support tickets that are {ticket_status}",
        ],
        "slots": {"ticket_status": ["open", "in_progress", "resolved", "closed"]},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", "/tickets", "GET",
                {"status": s["ticket_status"], "page": 1, "limit": 50}
            ))
        ),
    },
    {
        "id": "rest_crm_escalate_ticket",
        "category": "rest_crm_ticket",
        "complexity": 1,
        "prompt_variants": [
            "Escalate ticket {ticket_id} to critical priority",
            "Mark ticket {ticket_id} as critical urgency",
            "Raise the priority of ticket {ticket_id} to critical",
            "Upgrade ticket {ticket_id} to critical priority immediately",
        ],
        "slots": {"ticket_id": [1001, 2042, 3500, 9981]},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", f"/tickets/{s['ticket_id']}", "PUT",
                {"priority": "critical"},
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "rest_crm_resolve_ticket",
        "category": "rest_crm_ticket",
        "complexity": 1,
        "prompt_variants": [
            "Resolve ticket {ticket_id}",
            "Close ticket {ticket_id} as resolved",
            "Mark ticket {ticket_id} as resolved",
            "Set the status of ticket {ticket_id} to resolved",
        ],
        "slots": {"ticket_id": [1001, 2042, 3500, 9981]},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", f"/tickets/{s['ticket_id']}", "PUT",
                {"status": "resolved", "resolution_notes": "Issue resolved by support team."},
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "rest_notify_email",
        "category": "rest_notification",
        "complexity": 1,
        "prompt_variants": [
            "Send a {template_id} email to {email}",
            "Email {email} using the {template_id} template",
            "Dispatch a {template_id} notification email to {email}",
            "Trigger a {template_id} email for recipient {email}",
        ],
        "slots": {
            "email": ["user@example.com", "admin@corp.io", "support@enterprise.org"],
            "template_id": ["welcome_v1", "password_reset_v2", "account_suspended_v1", "ticket_created_v2"],
        },
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "notification_service", "/notifications/email", "POST",
                {
                    "to": [s["email"]],
                    "subject": s["template_id"].replace("_", " ").title(),
                    "template_id": s["template_id"],
                    "template_vars": {},
                },
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "rest_notify_sms",
        "category": "rest_notification",
        "complexity": 1,
        "prompt_variants": [
            "Send an SMS to {phone} saying '{message}'",
            "Text {phone} with the message: {message}",
            "Dispatch an SMS notification to {phone}",
            "Send a text message to {phone}: {message}",
        ],
        "slots": {
            "phone": ["+15550001234", "+15559876543", "+44207946001"],
            "message": [
                "Your account has been updated.",
                "A support ticket has been opened on your behalf.",
                "Action required: verify your account.",
            ],
        },
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "notification_service", "/notifications/sms", "POST",
                {"to": s["phone"], "message": s["message"]},
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "rest_check_notification_status",
        "category": "rest_notification",
        "complexity": 1,
        "prompt_variants": [
            "Check the delivery status of notification {notification_id}",
            "What is the status of notification {notification_id}?",
            "Poll the status for notification ID {notification_id}",
            "Look up delivery status for notification {notification_id}",
        ],
        "slots": {"notification_id": ["ntf_aabbcc", "ntf_112233", "ntf_xyz789"]},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "notification_service",
                f"/notifications/{s['notification_id']}/status",
                "GET", {}
            ))
        ),
    },

    # =========================================================
    # Mixed — Multi-step Cross-Service Plans
    # =========================================================
    {
        "id": "mixed_query_inactive_then_notify_email",
        "category": "mixed_sql_rest",
        "complexity": 2,
        "prompt_variants": [
            "Find all inactive users and send them a re-engagement email",
            "Query inactive users then email them with the re-engagement template",
            "Get inactive accounts from the database and dispatch re-engagement emails",
            "Pull inactive users and trigger a re-engagement email campaign",
        ],
        "slots": {},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                "SELECT user_id, email, full_name FROM users WHERE status = 'inactive'"
            )),
            _step(2, "REST_API", _rest(
                "notification_service", "/notifications/email", "POST",
                {
                    "to": ["{{step_1.email}}"],
                    "subject": "We miss you! Come back",
                    "template_id": "re_engagement_v1",
                    "template_vars": {"full_name": "{{step_1.full_name}}"},
                },
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "mixed_query_pending_orders_then_create_ticket",
        "category": "mixed_sql_rest",
        "complexity": 2,
        "prompt_variants": [
            "Find all pending orders and open a support ticket for each affected user",
            "Query pending orders and create tickets for users with stuck orders",
            "Get orders stuck in pending state then file support tickets",
            "Pull all pending orders and create a high-priority ticket for each user",
        ],
        "slots": {},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                "SELECT DISTINCT o.user_id, o.order_id, u.email "
                "FROM orders o JOIN users u ON o.user_id = u.user_id "
                "WHERE o.status = 'pending' "
                "AND o.created_at < NOW() - INTERVAL 48 HOUR"
            )),
            _step(2, "REST_API", _rest(
                "crm_service", "/tickets", "POST",
                {
                    "user_id": "{{step_1.user_id}}",
                    "subject": "Pending order delay",
                    "description": "Order {{step_1.order_id}} has been in pending status for over 48 hours.",
                    "priority": "high",
                },
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "mixed_suspend_user_then_notify",
        "category": "mixed_sql_rest",
        "complexity": 2,
        "prompt_variants": [
            "Suspend user {user_id} in CRM and send them a suspension notification email",
            "Set user {user_id} to suspended status and email them an account suspension notice",
            "Update user {user_id} to suspended via CRM then send a suspension email",
            "Suspend account {user_id} and notify the user via email",
        ],
        "slots": {"user_id": [42, 101, 255]},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", f"/users/{s['user_id']}", "PUT",
                {"status": "suspended"},
                JSON_HEADER
            )),
            _step(2, "REST_API", _rest(
                "notification_service", "/notifications/email", "POST",
                {
                    "to": ["{{step_1.email}}"],
                    "subject": "Your account has been suspended",
                    "template_id": "account_suspended_v1",
                    "template_vars": {"user_id": s["user_id"]},
                },
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "mixed_top_users_send_vip_email",
        "category": "mixed_sql_rest",
        "complexity": 3,
        "prompt_variants": [
            "Find the top {n} users by order value and email them a VIP upgrade offer",
            "Query the {n} highest spenders and send them a VIP promotion email",
            "Get our top {n} customers by revenue and send a VIP upgrade email",
            "Identify the {n} best customers by spend and notify them of their VIP status",
        ],
        "slots": {"n": [10, 25, 50]},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                f"SELECT u.user_id, u.email, u.full_name, SUM(o.total_amount) AS lifetime_value "
                f"FROM users u JOIN orders o ON u.user_id = o.user_id "
                f"WHERE u.status = 'active' "
                f"GROUP BY u.user_id, u.email, u.full_name "
                f"ORDER BY lifetime_value DESC LIMIT {s['n']}"
            )),
            _step(2, "REST_API", _rest(
                "notification_service", "/notifications/email", "POST",
                {
                    "to": ["{{step_1.email}}"],
                    "subject": "Congratulations — You're a VIP!",
                    "template_id": "vip_upgrade_v1",
                    "template_vars": {"full_name": "{{step_1.full_name}}", "lifetime_value": "{{step_1.lifetime_value}}"},
                },
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "mixed_create_user_then_send_welcome",
        "category": "mixed_sql_rest",
        "complexity": 2,
        "prompt_variants": [
            "Create a new user {email} in CRM and send them a welcome email",
            "Onboard {email} as a new user and dispatch a welcome email",
            "Register {email} in CRM then send the welcome email template",
            "Add {email} as a new active user and trigger a welcome notification",
        ],
        "slots": {
            "email": ["newuser@corp.com", "recruit@enterprise.io", "hire@example.org"],
            "full_name": ["Dana Lee", "Evan Torres", "Fiona Walsh"],
        },
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", "/users", "POST",
                {"email": s["email"], "full_name": s["full_name"], "status": "active"},
                JSON_HEADER
            )),
            _step(2, "REST_API", _rest(
                "notification_service", "/notifications/email", "POST",
                {
                    "to": [s["email"]],
                    "subject": "Welcome aboard!",
                    "template_id": "welcome_v1",
                    "template_vars": {"full_name": s["full_name"]},
                },
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "mixed_query_users_get_tickets_notify",
        "category": "mixed_sql_rest",
        "complexity": 3,
        "prompt_variants": [
            "Find suspended users, open a review ticket for each, and SMS them",
            "Query all suspended accounts, create tickets for each, then send an SMS notification",
            "Pull suspended users, file a review ticket per user, and send them an SMS",
            "Get suspended users, create CRM tickets, and send SMS alerts to each",
        ],
        "slots": {},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                "SELECT user_id, email FROM users WHERE status = 'suspended'"
            )),
            _step(2, "REST_API", _rest(
                "crm_service", "/tickets", "POST",
                {
                    "user_id": "{{step_1.user_id}}",
                    "subject": "Account suspension review",
                    "description": "Automated review ticket for suspended account.",
                    "priority": "medium",
                },
                JSON_HEADER
            )),
            _step(3, "REST_API", _rest(
                "notification_service", "/notifications/sms", "POST",
                {
                    "to": "{{step_1.phone}}",
                    "message": "Your account has been suspended. Ticket {{step_2.ticket_id}} has been opened.",
                },
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "mixed_get_crm_users_then_bulk_sms",
        "category": "mixed_sql_rest",
        "complexity": 2,
        "prompt_variants": [
            "Fetch all {status} users from CRM and send each an SMS notification",
            "Get {status} CRM users then send them an SMS update",
            "Pull {status} users via CRM API and dispatch bulk SMS",
            "Retrieve {status} users from CRM and send a text message to each",
        ],
        "slots": {"status": ["active", "inactive"]},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", "/users", "GET",
                {"status": s["status"], "limit": 100}
            )),
            _step(2, "REST_API", _rest(
                "notification_service", "/notifications/sms", "POST",
                {
                    "to": "{{step_1.phone}}",
                    "message": "Important update from our team. Please log in to your account.",
                },
                JSON_HEADER
            ))
        ),
    },
]

# ---------------------------------------------------------------------------
# Edge-case templates — three failure modes a production model must handle
#
#   edge_type = "ambiguous_intent"   prompt is vague; model must make the
#                                    most defensible default choice
#   edge_type = "param_trap"         prompt uses informal language that maps
#                                    to invalid enum values; model must
#                                    canonicalize (e.g. "urgent"→"high")
#   edge_type = "sparse_optional"    optional fields must be omitted, not
#                                    hallucinated with dummy values
#   edge_type = "multistep_dep"      3–4 step plans with explicit
#                                    {{step_N.field}} data-flow references
# ---------------------------------------------------------------------------

EDGE_CASE_TEMPLATES: list[dict] = [

    # =========================================================
    # Ambiguous Intent — model must infer reasonable defaults
    # =========================================================
    {
        "id": "edge_ambiguous_notify_user",
        "category": "edge_ambiguous",
        "complexity": 2,
        "edge_type": "ambiguous_intent",
        "prompt_variants": [
            "Notify user {user_id}",
            "Contact user {user_id}",
            "Reach out to user {user_id}",
            "Send an update to user {user_id}",
        ],
        # Ground truth: look up the user first (to get email), then send email
        # (email is the safer default over SMS when channel is unspecified)
        "slots": {"user_id": [42, 101, 255]},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", f"/users/{s['user_id']}", "GET", {}
            )),
            _step(2, "REST_API", _rest(
                "notification_service", "/notifications/email", "POST",
                {
                    "to": ["{{step_1.email}}"],
                    "subject": "Account Update",
                    "template_id": "generic_update_v1",
                    "template_vars": {"user_id": s["user_id"]},
                },
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "edge_ambiguous_handle_issue",
        "category": "edge_ambiguous",
        "complexity": 1,
        "edge_type": "ambiguous_intent",
        "prompt_variants": [
            "Handle the issue for user {user_id}",
            "Take care of user {user_id}'s problem",
            "Address user {user_id}'s concern",
            "Deal with user {user_id}'s request",
        ],
        # Ground truth: create a medium-priority ticket (most conservative action)
        "slots": {"user_id": [42, 101, 255, 999]},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", "/tickets", "POST",
                {
                    "user_id": s["user_id"],
                    "subject": "User-reported issue",
                    "description": f"Issue reported by user {s['user_id']}. Requires investigation.",
                    "priority": "medium",
                },
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "edge_ambiguous_get_user_info",
        "category": "edge_ambiguous",
        "complexity": 1,
        "edge_type": "ambiguous_intent",
        "prompt_variants": [
            "Get info on user {user_id}",
            "What do we know about user {user_id}?",
            "Pull user {user_id}'s details",
            "Look up user {user_id}",
        ],
        # Ground truth: CRM REST API preferred over SQL for live user state
        "slots": {"user_id": [42, 101, 255, 999]},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", f"/users/{s['user_id']}", "GET", {}
            ))
        ),
    },

    # =========================================================
    # Parameter Traps — informal language → wrong enum values
    # =========================================================
    {
        "id": "edge_trap_urgent_ticket",
        "category": "edge_param_trap",
        "complexity": 1,
        "edge_type": "param_trap",
        "prompt_variants": [
            "Create an urgent ticket for user {user_id} about {subject}",
            "Open an emergency support ticket for user {user_id}",
            "File a ASAP ticket for user {user_id} about {subject}",
            "Submit an urgent-priority issue for user {user_id}",
        ],
        # "urgent" / "ASAP" / "emergency" → canonical enum value is "critical"
        "slots": {
            "user_id": [42, 101, 255],
            "subject": ["system outage", "data loss", "security breach"],
        },
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", "/tickets", "POST",
                {
                    "user_id": s["user_id"],
                    "subject": s["subject"].capitalize(),
                    "description": f"Urgent issue: {s['subject']} affecting user {s['user_id']}.",
                    "priority": "critical",
                },
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "edge_trap_mark_ticket_done",
        "category": "edge_param_trap",
        "complexity": 1,
        "edge_type": "param_trap",
        "prompt_variants": [
            "Mark ticket {ticket_id} as done",
            "Close out ticket {ticket_id}",
            "Finish ticket {ticket_id}",
            "Set ticket {ticket_id} to complete",
        ],
        # "done" / "complete" / "finished" → canonical enum value is "resolved"
        "slots": {"ticket_id": [1001, 2042, 3500]},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", f"/tickets/{s['ticket_id']}", "PUT",
                {"status": "resolved", "resolution_notes": "Issue resolved and closed."},
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "edge_trap_deactivate_user",
        "category": "edge_param_trap",
        "complexity": 1,
        "edge_type": "param_trap",
        "prompt_variants": [
            "Deactivate user {user_id}",
            "Disable user account {user_id}",
            "Turn off user {user_id}'s account",
            "Make user {user_id} inactive",
        ],
        # "deactivate" / "disable" → canonical enum value is "inactive" (not "deactivated")
        "slots": {"user_id": [42, 101, 255, 999]},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", f"/users/{s['user_id']}", "PUT",
                {"status": "inactive"},
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "edge_trap_archive_ticket",
        "category": "edge_param_trap",
        "complexity": 1,
        "edge_type": "param_trap",
        "prompt_variants": [
            "Archive ticket {ticket_id}",
            "Put ticket {ticket_id} in archive",
            "Retire ticket {ticket_id}",
            "Move ticket {ticket_id} to archive",
        ],
        # "archive" / "retire" → canonical enum value is "closed"
        "slots": {"ticket_id": [1001, 2042, 3500]},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", f"/tickets/{s['ticket_id']}", "PUT",
                {"status": "closed", "resolution_notes": "Ticket closed and archived."},
                JSON_HEADER
            ))
        ),
    },

    # =========================================================
    # Sparse Optional Fields — model must NOT hallucinate extras
    # =========================================================
    {
        "id": "edge_sparse_email_minimal",
        "category": "edge_sparse_optional",
        "complexity": 1,
        "edge_type": "sparse_optional",
        "prompt_variants": [
            "Send a welcome email to {email}",
            "Email {email} a welcome message",
            "Fire off a welcome email to {email}",
            "Send the welcome template to {email}",
        ],
        # headers=None, no cc, no reply_to, no template_vars — only required fields
        "slots": {"email": ["alice@corp.com", "bob@enterprise.io", "carol@example.org"]},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "notification_service", "/notifications/email", "POST",
                {
                    "to": [s["email"]],
                    "subject": "Welcome!",
                    "template_id": "welcome_v1",
                    "template_vars": {},
                }
                # headers intentionally omitted → None in schema
            ))
        ),
    },
    {
        "id": "edge_sparse_sms_minimal",
        "category": "edge_sparse_optional",
        "complexity": 1,
        "edge_type": "sparse_optional",
        "prompt_variants": [
            "Send an SMS to {phone}",
            "Text {phone}",
            "Send a quick text to {phone}",
            "Ping {phone} via SMS",
        ],
        # No sender_id — optional field must be omitted, not set to null or ""
        "slots": {
            "phone": ["+15550001234", "+15559876543"],
            "message": ["Your account has been updated.", "Action required on your account."],
        },
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "notification_service", "/notifications/sms", "POST",
                {"to": s["phone"], "message": s["message"]}
                # sender_id intentionally omitted
            ))
        ),
    },
    {
        "id": "edge_sparse_list_users_no_filter",
        "category": "edge_sparse_optional",
        "complexity": 1,
        "edge_type": "sparse_optional",
        "prompt_variants": [
            "List all users",
            "Show me every user in the system",
            "Get all users",
            "Retrieve the full user list",
        ],
        # No status filter, no pagination params — minimal valid GET call
        "slots": {},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", "/users", "GET", {}
            ))
        ),
    },
    {
        "id": "edge_sparse_create_ticket_minimal",
        "category": "edge_sparse_optional",
        "complexity": 1,
        "edge_type": "sparse_optional",
        "prompt_variants": [
            "Open a ticket for user {user_id}",
            "Create a support ticket for user {user_id}",
            "File a ticket for user {user_id}",
            "Submit a support request for user {user_id}",
        ],
        # priority omitted (schema default is "medium") — model must not guess "high"
        "slots": {"user_id": [42, 101, 255, 999]},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", "/tickets", "POST",
                {
                    "user_id": s["user_id"],
                    "subject": "Support request",
                    "description": f"Support ticket opened for user {s['user_id']}.",
                    "priority": "medium",
                },
                JSON_HEADER
            ))
        ),
    },

    # =========================================================
    # Multi-step Dependencies — explicit {{step_N.field}} chains
    # =========================================================
    {
        "id": "edge_dep_3step_sql_ticket_email",
        "category": "edge_multistep_dep",
        "complexity": 3,
        "edge_type": "multistep_dep",
        "prompt_variants": [
            "Find inactive users, open a review ticket for each, and email them a notification",
            "Query inactive accounts, create tickets for them, and send each user an email",
            "Pull inactive users from DB, file a ticket per user, then email them",
            "Get all inactive users, create CRM tickets, and notify each via email",
        ],
        "slots": {},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                "SELECT user_id, email, full_name FROM users WHERE status = 'inactive'"
            )),
            _step(2, "REST_API", _rest(
                "crm_service", "/tickets", "POST",
                {
                    "user_id": "{{step_1.user_id}}",
                    "subject": "Inactive account review",
                    "description": "Automated review ticket for inactive account {{step_1.user_id}}.",
                    "priority": "low",
                },
                JSON_HEADER
            )),
            _step(3, "REST_API", _rest(
                "notification_service", "/notifications/email", "POST",
                {
                    "to": ["{{step_1.email}}"],
                    "subject": "Account activity notice",
                    "template_id": "account_review_v1",
                    "template_vars": {
                        "full_name": "{{step_1.full_name}}",
                        "ticket_id": "{{step_2.ticket_id}}",
                    },
                },
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "edge_dep_3step_crm_ticket_sms",
        "category": "edge_multistep_dep",
        "complexity": 3,
        "edge_type": "multistep_dep",
        "prompt_variants": [
            "Fetch user {user_id} from CRM, create a high-priority ticket, then SMS them the ticket ID",
            "Look up user {user_id} in CRM, file a critical ticket, and send an SMS confirmation",
            "Get user {user_id} details, open a high ticket, and text them about it",
            "Retrieve user {user_id} from CRM, create a ticket, then notify via SMS",
        ],
        "slots": {"user_id": [42, 101, 255]},
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", f"/users/{s['user_id']}", "GET", {}
            )),
            _step(2, "REST_API", _rest(
                "crm_service", "/tickets", "POST",
                {
                    "user_id": s["user_id"],
                    "subject": "Escalated support case",
                    "description": "Ticket auto-created from user lookup flow.",
                    "priority": "high",
                },
                JSON_HEADER
            )),
            _step(3, "REST_API", _rest(
                "notification_service", "/notifications/sms", "POST",
                {
                    "to": "{{step_1.phone}}",
                    "message": "Ticket {{step_2.ticket_id}} has been opened for your account.",
                },
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "edge_dep_4step_sql_update_ticket_email",
        "category": "edge_multistep_dep",
        "complexity": 3,
        "edge_type": "multistep_dep",
        "prompt_variants": [
            "Find all pending orders older than 48 hours, suspend those users in CRM, create tickets, and email them",
            "Query long-pending orders, suspend the user accounts in CRM, open tickets for each, and send emails",
            "Pull orders stuck in pending for 2+ days, deactivate the users, file tickets, and notify via email",
            "Get overdue pending orders, update user status to suspended, create review tickets, then send notifications",
        ],
        "slots": {},
        "make_plan": lambda s: _plan(
            _step(1, "SQL", _sql(
                "SELECT DISTINCT o.user_id, u.email, u.full_name "
                "FROM orders o JOIN users u ON o.user_id = u.user_id "
                "WHERE o.status = 'pending' "
                "AND o.created_at < NOW() - INTERVAL 48 HOUR "
                "AND u.status = 'active'"
            )),
            _step(2, "REST_API", _rest(
                "crm_service", "/users/{{step_1.user_id}}", "PUT",
                {"status": "suspended"},
                JSON_HEADER
            )),
            _step(3, "REST_API", _rest(
                "crm_service", "/tickets", "POST",
                {
                    "user_id": "{{step_1.user_id}}",
                    "subject": "Account suspended — overdue order",
                    "description": "Account suspended due to order pending >48h. Requires review.",
                    "priority": "high",
                },
                JSON_HEADER
            )),
            _step(4, "REST_API", _rest(
                "notification_service", "/notifications/email", "POST",
                {
                    "to": ["{{step_1.email}}"],
                    "subject": "Your account has been suspended",
                    "template_id": "account_suspended_v1",
                    "template_vars": {
                        "full_name": "{{step_1.full_name}}",
                        "ticket_id": "{{step_3.ticket_id}}",
                    },
                },
                JSON_HEADER
            ))
        ),
    },
    {
        "id": "edge_dep_2step_create_user_verify",
        "category": "edge_multistep_dep",
        "complexity": 2,
        "edge_type": "multistep_dep",
        "prompt_variants": [
            "Create user {email} in CRM and immediately send them a verification email using their new user ID",
            "Onboard {email} via CRM then email them a verification link with their new account ID",
            "Register {email} as a new user and dispatch a verification email referencing their new ID",
            "Add {email} to CRM and send a verification email with the generated user ID",
        ],
        "slots": {
            "email": ["newuser@corp.com", "recruit@enterprise.io", "hire@example.org"],
            "full_name": ["Dana Lee", "Evan Torres", "Fiona Walsh"],
        },
        "make_plan": lambda s: _plan(
            _step(1, "REST_API", _rest(
                "crm_service", "/users", "POST",
                {"email": s["email"], "full_name": s["full_name"], "status": "active"},
                JSON_HEADER
            )),
            _step(2, "REST_API", _rest(
                "notification_service", "/notifications/email", "POST",
                {
                    "to": [s["email"]],
                    "subject": "Verify your account",
                    "template_id": "email_verification_v1",
                    "template_vars": {
                        "full_name": s["full_name"],
                        "user_id": "{{step_1.user_id}}",
                    },
                },
                JSON_HEADER
            ))
        ),
    },
]

ALL_TEMPLATES: list[dict] = TEMPLATES + EDGE_CASE_TEMPLATES
