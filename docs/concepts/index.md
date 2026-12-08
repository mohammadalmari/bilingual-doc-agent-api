# Concepts

Topics that span several parts of the code: what each is, why it is built
that way, and where the code lives.

| Page | What it covers |
| ---- | -------------- |
| [Citations](citations.md) | Passage handles, the two numbers of a page, how a handle becomes a citation and when it is stripped |
| [Database](database.md) | The one engine, the session per request, who commits, the connection string, migrations, the health check |
| [The service credential](service-credential.md) | How the API answers the web app only: the bearer token, which routes need it, the setting and its development default |
| [Testing](testing.md) | The throwaway test database, the shared app, what is reset between tests, the coverage minimum, the commands |
| [Tracing](tracing.md) | The optional Langfuse profile: one trace per question, what is in it, how cost is priced, why tracing off loads nothing |

## Adding a concept

Create the page with the concept outline (see the `documentation` skill) and
add a row here.
