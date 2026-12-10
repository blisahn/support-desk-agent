# Ticket Statuses and Response Times

## Statuses

- **open**: The ticket was created and is waiting to be picked up.
- **in_progress**: A support agent is working on it.
- **waiting_for_customer**: We need more information or a document from you. The ticket is paused
  until you reply.
- **resolved**: The issue is fixed. You can reopen the ticket within 7 days by replying to it.
- **closed**: The ticket is archived and cannot be reopened. Create a new ticket instead.

## Priorities and first response time

| Priority | First response | Example |
|----------|----------------|---------|
| high     | 4 business hours | Cannot log in, payment failing |
| medium   | 1 business day | Wrong statement details |
| low      | 3 business days | General questions, feature requests |

## Waiting for customer

If a ticket stays in `waiting_for_customer` for 10 days without a reply, it is resolved
automatically. Replying to the ticket moves it back to `in_progress`.
