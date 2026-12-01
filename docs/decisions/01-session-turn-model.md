
### Decisions for later 
- prompts are queued, and send_now can cancel the running turn VS now:a second submit waits ; 
    an actor with a command channel, a prompt queue and send_now
- system prompt: stores it in the history as the leading System message. When a client attaches, 
    ReplaceSystemPrompt "swaps only the leading System message, keeping user/assistant turns
- the saved file shows exactly what the model saw, which helps with debugging and replaying, 
    and the prompt is tied to the session.
- in chat also handle SIGINT for interrupts in windows machine.
- decision about origin of the given message or event, user is addressed, other are left!
- handling generation in non stream way.
- user_id attached to given session