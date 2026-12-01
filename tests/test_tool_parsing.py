# Copyright © 2026 Apple Inc.

import unittest
from types import SimpleNamespace

from mlx_lm.generate import TextStateMachine
from mlx_lm.tool_parsers import (
    function_gemma,
    gemma4,
    glm47,
    json_tools,
    kimi_k2,
    kimi_k3,
    longcat,
    minicpm5,
    minimax_m2,
    mistral,
    muse_spark,
    pythonic,
    qwen3_coder,
)


class TestToolParsing(unittest.TestCase):
    def test_parsers(self):
        test_cases = [
            ("call:multiply{a:12234585,b:48838483920}", function_gemma),
            ("call:multiply{a:12234585,b:48838483920}", gemma4),
            (
                '{"name": "multiply", "arguments": {"a": 12234585, "b": 48838483920}}',
                glm47,
            ),
            ("multiply a=12234585 b=48838483920", glm47),
            (
                "multiply<arg_key>a</arg_key><arg_value>12234585</arg_value><arg_key>b</arg_key><arg_value>48838483920</arg_value>",
                glm47,
            ),
            (
                '{"name": "multiply", "arguments": {"a": 12234585, "b": 48838483920}}',
                json_tools,
            ),
            (
                '<invoke name="multiply">\n<parameter name="a">12234585</parameter>\n<parameter name="b">48838483920</parameter>\n</invoke>',
                minimax_m2,
            ),
            (
                '<function name="multiply"><param name="a">12234585</param><param name="b">48838483920</param></function>',
                minicpm5,
            ),
            (
                "<function=multiply>\n<parameter=a>\n12234585\n</parameter>\n<parameter=b>\n48838483920\n</parameter>\n</function>",
                qwen3_coder,
            ),
            (
                "multiply<longcat_arg_key>a</longcat_arg_key>\n<longcat_arg_value>12234585</longcat_arg_value>\n<longcat_arg_key>b</longcat_arg_key>\n<longcat_arg_value>48838483920</longcat_arg_value>",
                longcat,
            ),
            (
                '{"name": "multiply", "arguments": {"a": 12234585, "b": 48838483920}}',
                longcat,
            ),
            (
                "[multiply(a=12234585, b=48838483920)]",
                pythonic,
            ),
            (
                'multiply[ARGS]{"a": 12234585, "b": 48838483920}',
                mistral,
            ),
            (
                '<atem:invoke name="multiply">\n<atem:parameter name="a">12234585</atem:parameter><atem:parameter name="b">48838483920</atem:parameter>\n</atem:invoke>',
                muse_spark,
            ),
        ]

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "multiply",
                    "description": "Multiply two numbers.",
                    "parameters": {
                        "type": "object",
                        "required": ["a", "b"],
                        "properties": {
                            "a": {"type": "number", "description": "a is a number"},
                            "b": {"type": "number", "description": "b is a number"},
                        },
                    },
                },
            }
        ]

        for test_case, parser in test_cases:
            with self.subTest(parser=parser):
                tool_call = parser.parse_tool_call(test_case, tools)
                expected = {
                    "name": "multiply",
                    "arguments": {"a": 12234585, "b": 48838483920},
                }
                self.assertEqual(tool_call, expected)

        test_cases = [
            (
                "call:get_current_temperature{location:<escape>London<escape>}",
                function_gemma,
            ),
            (
                'call:get_current_temperature{location:<|"|>London<|"|>}',
                gemma4,
            ),
            (
                'get_current_temperature<arg_key>location</arg_key><arg_value>"London"</arg_value>',
                glm47,
            ),
            (
                '{"name": "get_current_temperature", "arguments": {"location": "London"}}',
                json_tools,
            ),
            (
                '<invoke name="get_current_temperature">\n<parameter name="location">London</parameter>\n</invoke>',
                minimax_m2,
            ),
            (
                '<function name="get_current_temperature"><param name="location">London</param></function>',
                minicpm5,
            ),
            (
                "<function=get_current_temperature>\n<parameter=location>\nLondon\n</parameter>\n</function>",
                qwen3_coder,
            ),
            (
                "get_current_temperature<longcat_arg_key>location</longcat_arg_key>\n<longcat_arg_value>London</longcat_arg_value>",
                longcat,
            ),
            (
                '{"name": "get_current_temperature", "arguments": {"location": "London"}}',
                longcat,
            ),
            (
                '[get_current_temperature(location="London")]',
                pythonic,
            ),
            (
                'get_current_temperature[ARGS]{"location": "London"}',
                mistral,
            ),
            (
                '<atem:invoke name="get_current_temperature">\n<atem:parameter name="location">London</atem:parameter>\n</atem:invoke>',
                muse_spark,
            ),
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_current_temperature",
                    "description": "Get the current temperature.",
                    "parameters": {
                        "type": "object",
                        "required": ["location"],
                        "properties": {
                            "location": {"type": "str", "description": "The location."},
                        },
                    },
                },
            }
        ]

        for test_case, parser in test_cases:
            with self.subTest(parser=parser):
                tool_call = parser.parse_tool_call(test_case, tools)
                expected = {
                    "name": "get_current_temperature",
                    "arguments": {"location": "London"},
                }
                self.assertEqual(tool_call, expected)

    def test_glm47_string_typed_args(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "postal_code": {"type": "string"},
                            "days": {"type": "integer"},
                        },
                    },
                },
            }
        ]
        # Laguna puts each pair on its own line. A string-typed argument stays a
        # string even when it parses as a number.
        test_case = (
            "get_weather\n"
            "<arg_key>postal_code</arg_key>\n<arg_value>123</arg_value>\n"
            "<arg_key>days</arg_key>\n<arg_value>3</arg_value>"
        )
        self.assertEqual(
            glm47.parse_tool_call(test_case, tools),
            {"name": "get_weather", "arguments": {"postal_code": "123", "days": 3}},
        )

    def test_pythonic_single_quoted_args_with_commas(self):
        # LFM2.5 emits single-quoted strings; embedded commas must not truncate
        test_case = "[write(filePath='/tmp/hello.py', " "content='# Hello, world!')]"
        tool_call = pythonic.parse_tool_call(test_case, None)
        self.assertEqual(tool_call["name"], "write")
        self.assertEqual(tool_call["arguments"]["filePath"], "/tmp/hello.py")
        self.assertEqual(tool_call["arguments"]["content"], "# Hello, world!")

        # Double-quoted still works
        test_case = '[search(query="hello, world")]'
        tool_call = pythonic.parse_tool_call(test_case, None)
        self.assertEqual(tool_call["arguments"]["query"], "hello, world")

    def test_qwen3_coder_single_quoted_params(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filters": {"type": "object"},
                            "tags": {"type": "array"},
                        },
                    },
                },
            }
        ]

        # single-quoted dict (python-style, not valid JSON)
        test_case = (
            "<function=search>"
            "<parameter=filters>{'category': 'books', 'in_stock': True}</parameter>"
            "<parameter=tags>['fiction', 'new']</parameter>"
            "</function>"
        )
        tool_call = qwen3_coder.parse_tool_call(test_case, tools)
        self.assertEqual(tool_call["name"], "search")
        self.assertEqual(
            tool_call["arguments"]["filters"],
            {"category": "books", "in_stock": True},
        )
        self.assertEqual(tool_call["arguments"]["tags"], ["fiction", "new"])

        # valid JSON (double-quoted) should still work
        test_case = (
            "<function=search>"
            '<parameter=filters>{"category": "books"}</parameter>'
            '<parameter=tags>["fiction", "new"]</parameter>'
            "</function>"
        )
        tool_call = qwen3_coder.parse_tool_call(test_case, tools)
        self.assertEqual(tool_call["arguments"]["filters"], {"category": "books"})
        self.assertEqual(tool_call["arguments"]["tags"], ["fiction", "new"])

    def test_qwen3_coder_untyped_param(self):
        # Without a top-level "type", only JSON objects and arrays are parsed.
        schema = {"anyOf": [{"type": "object"}, {"type": "array"}, {"type": "string"}]}
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "parameters": {"type": "object", "properties": {"value": schema}},
                },
            }
        ]
        test_cases = [
            ('{"kind": "new"}', {"kind": "new"}),
            ('["a", "b"]', ["a", "b"]),
            ("plain text", "plain text"),
            ('["unfinished"', '["unfinished"'),
            ("123", "123"),
            ('"quoted"', '"quoted"'),
        ]
        for value, expected in test_cases:
            with self.subTest(value=value):
                call = f"<function=f><parameter=value>{value}</parameter></function>"
                tool_call = qwen3_coder.parse_tool_call(call, tools)
                self.assertEqual(tool_call["arguments"], {"value": expected})

    def test_pythonic_nested_args(self):
        # Containers are rendered with tojson, so they hold true/false/null.
        test_case = (
            "[grocery.orderIngredients("
            'ingredientList=[{"name": "noodles", "organic": true, "unit": null}], '
            'deliveryAddress="845 Willow Lane, Springfield, IL 62704")]'
        )
        self.assertEqual(
            pythonic.parse_tool_call(test_case, None),
            {
                "name": "grocery.orderIngredients",
                "arguments": {
                    "ingredientList": [
                        {"name": "noodles", "organic": True, "unit": None}
                    ],
                    "deliveryAddress": "845 Willow Lane, Springfield, IL 62704",
                },
            },
        )

    def test_pythonic_parallel_calls(self):
        test_case = '[get_time(location="Paris"), get_temperature(location="Tokyo")]'
        self.assertEqual(
            pythonic.parse_tool_call(test_case, None),
            [
                {"name": "get_time", "arguments": {"location": "Paris"}},
                {"name": "get_temperature", "arguments": {"location": "Tokyo"}},
            ],
        )

    def test_pythonic_invalid_calls(self):
        for test_case in ['[manim-video(mode="plan")]', 'get_time(location="Paris")']:
            with self.assertRaises(ValueError):
                pythonic.parse_tool_call(test_case, None)

    def test_gemma4(self):
        # Nested object
        test_case = 'call:configure{settings:{enabled:true,name:<|"|>test<|"|>}}'
        tool_call = gemma4.parse_tool_call(test_case, None)
        self.assertEqual(tool_call["name"], "configure")
        self.assertEqual(
            tool_call["arguments"],
            {"settings": {"enabled": True, "name": "test"}},
        )

        # Array of strings
        test_case = 'call:tag{items:[<|"|>foo<|"|>,<|"|>bar<|"|>]}'
        tool_call = gemma4.parse_tool_call(test_case, None)
        self.assertEqual(tool_call["name"], "tag")
        self.assertEqual(tool_call["arguments"], {"items": ["foo", "bar"]})

        # Mixed types
        test_case = 'call:search{query:<|"|>hello world<|"|>,limit:10,verbose:false}'
        tool_call = gemma4.parse_tool_call(test_case, None)
        self.assertEqual(tool_call["name"], "search")
        self.assertEqual(
            tool_call["arguments"],
            {"query": "hello world", "limit": 10, "verbose": False},
        )

        # Multiple tool calls in a single block (no delimiter between them)
        test_case = (
            'call:glob{pattern:<|"|>README*.md<|"|>}'
            'call:glob{pattern:<|"|>CONTRIBUTING.md<|"|>}'
        )
        tool_calls = gemma4.parse_tool_call(test_case, None)
        self.assertIsInstance(tool_calls, list)
        self.assertEqual(len(tool_calls), 2)
        self.assertEqual(tool_calls[0]["name"], "glob")
        self.assertEqual(tool_calls[0]["arguments"], {"pattern": "README*.md"})
        self.assertEqual(tool_calls[1]["name"], "glob")
        self.assertEqual(tool_calls[1]["arguments"], {"pattern": "CONTRIBUTING.md"})

        # Multiple tool calls with nested args
        test_case = (
            'call:search{query:<|"|>weather<|"|>,limit:5}'
            'call:configure{settings:{enabled:true,name:<|"|>test<|"|>}}'
        )
        tool_calls = gemma4.parse_tool_call(test_case, None)
        self.assertIsInstance(tool_calls, list)
        self.assertEqual(len(tool_calls), 2)
        self.assertEqual(tool_calls[0]["name"], "search")
        self.assertEqual(
            tool_calls[0]["arguments"],
            {"query": "weather", "limit": 5},
        )
        self.assertEqual(tool_calls[1]["name"], "configure")
        self.assertEqual(
            tool_calls[1]["arguments"],
            {"settings": {"enabled": True, "name": "test"}},
        )

        # Hyphenated function name (e.g. manim-video)
        test_case = (
            'call:manim-video{mode:<|"|>plan<|"|>,prompt:<|"|>explain KV caching<|"|>}'
        )
        tool_call = gemma4.parse_tool_call(test_case, None)
        self.assertEqual(tool_call["name"], "manim-video")
        self.assertEqual(
            tool_call["arguments"],
            {"mode": "plan", "prompt": "explain KV caching"},
        )

        # Braces inside a string argument (e.g. code snippets or markdown in content)
        test_case = (
            'call:skill_manage{action:<|"|>create<|"|>,'
            'content:<|"|>use a dict like {key: value} in your code<|"|>}'
        )
        tool_call = gemma4.parse_tool_call(test_case, None)
        self.assertEqual(tool_call["name"], "skill_manage")
        self.assertEqual(tool_call["arguments"]["action"], "create")
        self.assertIn("{", tool_call["arguments"]["content"])

    def test_mistral(self):
        # Single call with trailing natural-language text.
        test_case = 'get_weather[ARGS]{"city": "Paris"}\n\nLet me check that.'
        tool_call = mistral.parse_tool_call(test_case, None)
        self.assertEqual(
            tool_call, {"name": "get_weather", "arguments": {"city": "Paris"}}
        )

        # Multiple (parallel) tool calls concatenated into one segment,
        # separated by the "[TOOL_CALLS]" marker. These must all be returned as
        # a list rather than dropped. Hyphens are legal in tool names.
        test_case = (
            'get-weather[ARGS]{"city": "Paris"}'
            '[TOOL_CALLS]get_weather[ARGS]{"city": "Tokyo"}'
        )
        tool_calls = mistral.parse_tool_call(test_case, None)
        self.assertIsInstance(tool_calls, list)
        self.assertEqual(len(tool_calls), 2)
        self.assertEqual(
            tool_calls[0], {"name": "get-weather", "arguments": {"city": "Paris"}}
        )
        self.assertEqual(
            tool_calls[1], {"name": "get_weather", "arguments": {"city": "Tokyo"}}
        )

        # Multiple calls with no separator between them.
        test_case = 'a[ARGS]{"x": 1}b[ARGS]{"y": 2}'
        tool_calls = mistral.parse_tool_call(test_case, None)
        self.assertEqual(
            tool_calls,
            [
                {"name": "a", "arguments": {"x": 1}},
                {"name": "b", "arguments": {"y": 2}},
            ],
        )

        # Nested JSON and literal braces / "[ARGS]" inside a string must not
        # confuse the parser.
        test_case = (
            'run[ARGS]{"cmd": "echo {x} [ARGS] }", '
            '"opts": {"deep": [1, 2, {"k": "v"}]}}'
        )
        tool_call = mistral.parse_tool_call(test_case, None)
        self.assertEqual(tool_call["name"], "run")
        self.assertEqual(tool_call["arguments"]["cmd"], "echo {x} [ARGS] }")
        self.assertEqual(tool_call["arguments"]["opts"], {"deep": [1, 2, {"k": "v"}]})

        for test_case in (
            "just some prose, no call here",
            'a[ARGS]{"x": 1}b[ARGS]{"y":',
        ):
            with self.assertRaises(ValueError):
                mistral.parse_tool_call(test_case, None)

    def test_mistral_json_list(self):
        cases = [
            (
                '[{"name": "get_weather", "arguments": {"city": "Paris"}}]',
                {"name": "get_weather", "arguments": {"city": "Paris"}},
            ),
            (
                '[{"name": "c", "arguments": "{\\"e\\": \\"2+3\\"}", "id": "abcdefghi"}]',
                {"name": "c", "arguments": {"e": "2+3"}, "id": "abcdefghi"},
            ),
            (
                '[{"name": "a", "arguments": {}}, {"name": "b", "arguments": {}}]',
                [{"name": "a", "arguments": {}}, {"name": "b", "arguments": {}}],
            ),
            (
                '[{"name": "shell", "arguments": {"cmd": "run[ARGS]{}"}}]',
                {"name": "shell", "arguments": {"cmd": "run[ARGS]{}"}},
            ),
        ]
        for text, expected in cases:
            self.assertEqual(mistral.parse_tool_call(text, None), expected)

        # A malformed entry raises instead of falling back to the header parser.
        for text in (
            '[{"name": 1}]',
            '[{"name": 1, "arguments": {"cmd": "run[ARGS]{}"}}]',
        ):
            with self.assertRaises(ValueError):
                mistral.parse_tool_call(text, None)

    def test_kimi_k2(self):
        # Single tool call
        test_case = (
            "<|tool_call_begin|>functions.multiply:0<|tool_call_argument_begin|>"
            '{"a": 12234585, "b": 48838483920}<|tool_call_end|>'
        )
        tool_calls = kimi_k2.parse_tool_call(test_case, None)
        expected = [
            {
                "id": "functions.multiply:0",
                "name": "multiply",
                "arguments": {"a": 12234585, "b": 48838483920},
            }
        ]
        self.assertEqual(tool_calls, expected)

        # Multiple tool calls
        test_case = (
            "<|tool_call_begin|>functions.search:0<|tool_call_argument_begin|>"
            '{"query": "weather"}<|tool_call_end|>'
            "<|tool_call_begin|>functions.read_file:1<|tool_call_argument_begin|>"
            '{"path": "/tmp/test.txt"}<|tool_call_end|>'
        )
        tool_calls = kimi_k2.parse_tool_call(test_case, None)
        expected = [
            {
                "id": "functions.search:0",
                "name": "search",
                "arguments": {"query": "weather"},
            },
            {
                "id": "functions.read_file:1",
                "name": "read_file",
                "arguments": {"path": "/tmp/test.txt"},
            },
        ]
        self.assertEqual(tool_calls, expected)

    def test_kimi_k3(self):
        # Typed per-key arguments
        test_case = (
            '<|open|>call tool="multiply" index="1"<|sep|>'
            '<|open|>argument key="a" type="number"<|sep|>12234585<|close|>argument<|sep|>'
            '<|open|>argument key="b" type="number"<|sep|>48838483920<|close|>argument<|sep|>'
            "<|close|>call<|sep|>"
        )
        tool_calls = kimi_k3.parse_tool_call(test_case, None)
        expected = [
            {"name": "multiply", "arguments": {"a": 12234585, "b": 48838483920}}
        ]
        self.assertEqual(tool_calls, expected)

        # String argument stays raw, other types decode as JSON
        test_case = (
            '<|open|>call tool="search" index="1"<|sep|>'
            '<|open|>argument key="query" type="string"<|sep|>{"not": "json"}<|close|>argument<|sep|>'
            '<|open|>argument key="limit" type="number"<|sep|>5<|close|>argument<|sep|>'
            '<|open|>argument key="safe" type="boolean"<|sep|>true<|close|>argument<|sep|>'
            '<|open|>argument key="filters" type="array"<|sep|>["a", "b"]<|close|>argument<|sep|>'
            "<|close|>call<|sep|>"
        )
        tool_calls = kimi_k3.parse_tool_call(test_case, None)
        expected = [
            {
                "name": "search",
                "arguments": {
                    "query": '{"not": "json"}',
                    "limit": 5,
                    "safe": True,
                    "filters": ["a", "b"],
                },
            }
        ]
        self.assertEqual(tool_calls, expected)

        # Raw JSON object block
        test_case = (
            '<|open|>call tool="get_weather" index="1"<|sep|>'
            '<|open|>json type="object"<|sep|>{"city": "Tokyo"}<|close|>json<|sep|>'
            "<|close|>call<|sep|>"
        )
        tool_calls = kimi_k3.parse_tool_call(test_case, None)
        expected = [{"name": "get_weather", "arguments": {"city": "Tokyo"}}]
        self.assertEqual(tool_calls, expected)

        # Multiple calls in one tools section, escaped attribute values
        test_case = (
            '<|open|>call tool="say" index="1"<|sep|>'
            '<|open|>argument key="text" type="string"<|sep|>hi<|close|>argument<|sep|>'
            "<|close|>call<|sep|>"
            '<|open|>call tool="echo&amp;log" index="2"<|sep|>'
            "<|close|>call<|sep|>"
        )
        tool_calls = kimi_k3.parse_tool_call(test_case, None)
        expected = [
            {"name": "say", "arguments": {"text": "hi"}},
            {"name": "echo&log", "arguments": {}},
        ]
        self.assertEqual(tool_calls, expected)

        # Malformed call (missing tool name) does not discard valid siblings
        test_case = (
            '<|open|>call index="1"<|sep|>'
            "<|close|>call<|sep|>"
            '<|open|>call tool="say" index="2"<|sep|>'
            '<|open|>argument key="text" type="string"<|sep|>hi<|close|>argument<|sep|>'
            "<|close|>call<|sep|>"
        )
        tool_calls = kimi_k3.parse_tool_call(test_case, None)
        self.assertEqual(tool_calls, [{"name": "say", "arguments": {"text": "hi"}}])

        # Valid call followed by a call with a bad JSON block
        test_case = (
            '<|open|>call tool="say" index="1"<|sep|>'
            '<|open|>argument key="text" type="string"<|sep|>hi<|close|>argument<|sep|>'
            "<|close|>call<|sep|>"
            '<|open|>call tool="broken" index="2"<|sep|>'
            '<|open|>json type="object"<|sep|>{not json<|close|>json<|sep|>'
            "<|close|>call<|sep|>"
        )
        tool_calls = kimi_k3.parse_tool_call(test_case, None)
        self.assertEqual(tool_calls, [{"name": "say", "arguments": {"text": "hi"}}])

        # Truncated trailing call after a complete one
        test_case = (
            '<|open|>call tool="say" index="1"<|sep|>'
            '<|open|>argument key="text" type="string"<|sep|>hi<|close|>argument<|sep|>'
            "<|close|>call<|sep|>"
            '<|open|>call tool="cut" index="2"<|sep|>'
            '<|open|>argument key="x" type="num'
        )
        tool_calls = kimi_k3.parse_tool_call(test_case, None)
        self.assertEqual(tool_calls, [{"name": "say", "arguments": {"text": "hi"}}])

        # Nothing parseable still raises
        with self.assertRaises(ValueError):
            kimi_k3.parse_tool_call(
                '<|open|>call index="1"<|sep|><|close|>call<|sep|>', None
            )

    def test_minicpm5(self):
        properties = {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "metric": {"type": "boolean"},
            "note": {"type": ["string", "null"]},
            "opts": {"type": "object"},
        }
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "parameters": {"type": "object", "properties": properties},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "g",
                    "parameters": {
                        "type": "object",
                        "properties": {"nums": {"type": "array"}},
                    },
                },
            },
        ]
        test_cases = [
            # A caller can pass the text between the function markers.
            (
                '"f"><param name="city">Paris</param><param name="days">3</param>'
                '<param name="metric">true</param>',
                {"city": "Paris", "days": 3, "metric": True},
            ),
            (
                "<function name='f'>\n<param name='city'> Paris </param>\n</function>",
                {"city": "Paris"},
            ),
            (
                '<function name="f"><param name="days">3</param>'
                '<param name="city"><![CDATA[a\n<b>&</b>\n]]></param></function>',
                {"days": 3, "city": "a\n<b>&</b>\n"},
            ),
            # A stripped call may omit the final parameter's end tag.
            (
                '"f"><param name="city">Paris</param><param name="days">3',
                {"city": "Paris", "days": 3},
            ),
            ('<function name="f"><param name="city"></param></function>', {"city": ""}),
            # Nullable keeps its value; "None" stays a string.
            ('"f"><param name="note">Paris</param>', {"note": "Paris"}),
            ('"f"><param name="city">None</param>', {"city": "None"}),
            # History renders dicts in Python style.
            (
                '"f"><param name="opts">' "{'unit': 'c'}</param>",
                {"opts": {"unit": "c"}},
            ),
        ]
        for text, arguments in test_cases:
            with self.subTest(text=text):
                tool_call = minicpm5.parse_tool_call(text, tools)
                self.assertEqual(tool_call, {"name": "f", "arguments": arguments})

        tool_calls = minicpm5.parse_tool_call(
            '<function name="f"><param name="days">3</param></function>\n'
            '<function name="g"><param name="nums">[1, 2]</param></function>\n'
            '<function name="h"></function>',
            tools,
        )
        self.assertEqual(
            tool_calls,
            [
                {"name": "f", "arguments": {"days": 3}},
                {"name": "g", "arguments": {"nums": [1, 2]}},
            ],
        )

        with self.assertRaises(ValueError):
            minicpm5.parse_tool_call("no call here", tools)

    def test_minicpm5_response_modes(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "parameters": {
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            },
        ]
        parser = minicpm5.MiniCPM5ToolParser(tools)
        call = '<function name="f"><param name="city">Paris</param></function>'
        opening = '<function name="f"><param name="city"><![CDATA['
        cdata = (
            'a</function>b]]></param><param name="city">ignored</param>'
            '<param name="extra">1</param></function>'
        )
        cdata_call = {"name": "f", "arguments": {"city": "a</function>b"}}
        paris = {"name": "f", "arguments": {"city": "Paris"}}
        self.assertEqual(
            parser.parse("before " + opening + cdata + call + " after"),
            ("before  after", [cdata_call, paris]),
        )
        self.assertEqual(parser.feed("before <func"), ("before ", []))
        self.assertEqual(
            parser.feed(opening[len("<func") :] + "a</function>"), ("", [])
        )
        self.assertEqual(
            parser.finish(cdata[len("a</function>") :] + call + " after"),
            (" after", [cdata_call, paris]),
        )
        self.assertEqual(parser.feed(call + call), ("", [paris, paris]))
        self.assertEqual(parser.feed(" between "), (" between ", []))
        self.assertEqual(parser.finish(call + " tail"), (" tail", [paris]))

    def test_minicpm5_literal_and_incomplete_markup(self):
        tools = [{"function": {"name": "f"}}]
        call = '<function name="f"></function>'
        expected = [{"name": "f", "arguments": {}}]
        parser = minicpm5.MiniCPM5ToolParser(tools)
        self.assertEqual(
            parser.parse("use <function> then " + call),
            ("use <function> then ", expected),
        )
        self.assertEqual(
            parser.feed("use <function> then "), ("use <function> then ", [])
        )
        self.assertEqual(parser.feed(call + "Hello <func"), ("Hello ", expected))
        self.assertEqual(parser.finish(), ("<func", []))
        unfinished = '<function name="f">some unclosed text'
        self.assertEqual(parser.feed(unfinished), ("", []))
        self.assertEqual(parser.finish(), (unfinished, []))

    def test_minicpm5_cdata_and_composed_types(self):
        tools = [
            {
                "function": {
                    "name": "f",
                    "parameters": {
                        "properties": {
                            "city": {"type": "string"},
                            "n": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                        },
                    },
                }
            }
        ]
        parser = minicpm5.MiniCPM5ToolParser(tools)
        for raw, value in (("5", 5), ("null", None)):
            with self.subTest(raw=raw):
                text = (
                    '<function name="f"><param name="city"> <![CDATA[ Paris ]]>'
                    f'\n</param><param name="n">{raw}</param></function>'
                )
                self.assertEqual(
                    parser.parse(text),
                    ("", [{"name": "f", "arguments": {"city": " Paris ", "n": value}}]),
                )

    def test_minicpm5_schema_types(self):
        cases = [
            ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, "5", 5),
            ({"anyOf": [{"type": "string"}, {"type": "null"}]}, "5", "5"),
            ({"type": ["string", "null"]}, "5", "5"),
            ({"oneOf": [{"type": "boolean"}, {"type": "null"}]}, "true", True),
            ({"allOf": [{"type": "integer"}, {"minimum": 0}]}, "5", 5),
            ({"items": {"type": "integer"}}, "[1,2]", [1, 2]),
            ({"anyOf": [{"properties": {}}, {"type": "null"}]}, '{"k":5}', {"k": 5}),
        ]
        for spec, raw, value in cases:
            with self.subTest(spec=spec):
                schema = {"properties": {"v": spec}}
                tools = [{"function": {"name": "f", "parameters": schema}}]
                parser = minicpm5.MiniCPM5ToolParser(tools)
                text = f'<function name="f"><param name="v">{raw}</param></function>'
                expected = ("", [{"name": "f", "arguments": {"v": value}}])
                self.assertEqual(parser.parse(text), expected)
                self.assertEqual(parser.feed(text), expected)

    def test_minicpm5_cdata_boundaries(self):
        tools = [{"function": {"name": "weather"}}]

        def weather(city):
            return (
                f'<function name="weather"><param name="city">{city}</param></function>'
            )

        tokyo = weather("<![CDATA[Tokyo]]>")
        cases = {
            "closed_cdata": (
                weather("<![CDATA[Paris]]>") + tokyo,
                "",
                ["Paris", "Tokyo"],
            ),
            "missing_terminator_at_eof": (weather("<![CDATA[Paris"), "", ["Paris"]),
        }
        for gap in ("", " Continuing. ", weather("Berlin")):
            literal = (
                f'Paris</param></function>{gap}<function name="weather">'
                '<param name="city"><![CDATA[Tokyo'
            )
            cases["literal " + gap] = (
                weather(f"<![CDATA[{literal}]]>") + tokyo,
                "",
                [literal, "Tokyo"],
            )
        for name, (text, content, cities) in cases.items():
            calls = [
                {"name": "weather", "arguments": {"city": city}} for city in cities
            ]
            with self.subTest(case=name, stream=False):
                parser = minicpm5.MiniCPM5ToolParser(tools)
                self.assertEqual(parser.parse(text), (content, calls))
            with self.subTest(case=name, stream=True):
                parser = minicpm5.MiniCPM5ToolParser(tools)
                deltas = [parser.feed(character) for character in text]
                deltas.append(parser.finish())
                self.assertEqual("".join(part for part, _ in deltas), content)
                self.assertEqual(
                    [call for _, chunk_calls in deltas for call in chunk_calls], calls
                )

    def test_minicpm5_invalid_arguments_do_not_discard_other_calls(self):
        tools = [
            {
                "function": {
                    "name": "f",
                    "parameters": {"properties": {"items": {"type": "array"}}},
                },
            }
        ]
        good = '<function name="f"></function>'
        bad = '<function name="f"><param name="items">{1, 2}</param></function>'
        valid = {"name": "f", "arguments": {}}
        parser = minicpm5.MiniCPM5ToolParser(tools)
        self.assertEqual(parser.parse(good + bad + good), (bad, [valid, valid]))
        self.assertEqual(parser.finish(good + bad + good), (bad, [valid, valid]))
        for empty_tools in (None, []):
            with self.subTest(tools=empty_tools):
                parser = minicpm5.MiniCPM5ToolParser(empty_tools)
                self.assertEqual(parser.feed(good), (good, []))

    def test_minicpm5_reader_preserves_tokenizer_markers(self):
        tokenizer = SimpleNamespace(
            has_thinking=True,
            think_start="<analysis>",
            think_end="</analysis>",
            has_tool_calling=True,
            tool_call_start="<function name=",
            tool_call_end="</function>",
            structural_markers=("<separator>",),
            response_transitions={"normal": [("<extra_analysis>", "reasoning")]},
        )
        machine = TextStateMachine.from_tokenizer(tokenizer, include_tool_calls=False)
        tools = [{"function": {"name": "f"}}]
        example = '<function name="f"><param name="city">Paris</param></function>'
        real = (
            '<function name="f"><param name="city">'
            "<![CDATA[<analysis><separator>Tokyo</analysis>]]></param></function>"
        )
        output = (
            "<separator><analysis>example " + example + "</analysis>"
            "<extra_analysis>another thought</analysis>Answer<"
            + real
            + "analysis> tail"
        )
        expected = TextStateMachine.Delta(
            content="Answer<analysis> tail",
            reasoning="example " + example + "another thought",
            tool_calls=(
                {
                    "name": "f",
                    "arguments": {"city": "<analysis><separator>Tokyo</analysis>"},
                },
            ),
        )
        reader = minicpm5.MiniCPM5Reader(machine.reader(), tools)
        self.assertEqual(reader.finish(output), expected)
        reader = minicpm5.MiniCPM5Reader(machine.reader(), tools)
        delta = TextStateMachine.Delta()
        for character in output:
            delta += reader.feed(character)
        self.assertEqual(delta + reader.finish(), expected)

    def test_minimax_m2(self):
        test_case = (
            '<invoke name="search">\n'
            '<parameter name="query">weather</parameter>\n'
            "</invoke>\n"
            '<invoke name="read_file">\n'
            '<parameter name="path">/tmp/test.txt</parameter>\n'
            "</invoke>"
        )
        expected = [
            {"name": "search", "arguments": {"query": "weather"}},
            {"name": "read_file", "arguments": {"path": "/tmp/test.txt"}},
        ]
        tool_calls = minimax_m2.parse_tool_call(test_case, None)
        self.assertEqual(expected, tool_calls)

    def test_muse_spark(self):
        # The server strips the markers.
        test_case = (
            '\n<atem:invoke name="search">\n'
            '<atem:parameter name="query">weather in Paris</atem:parameter>'
            '<atem:parameter name="limit">5</atem:parameter>'
            '<atem:parameter name="ratio">0.5</atem:parameter>'
            '<atem:parameter name="safe">true</atem:parameter>'
            '<atem:parameter name="tags">["a", "b"]</atem:parameter>'
            '<atem:parameter name="filters">{"unit": "c"}</atem:parameter>\n'
            "</atem:invoke>\n"
        )
        self.assertEqual(
            muse_spark.parse_tool_call(test_case, None),
            {
                "name": "search",
                "arguments": {
                    "query": "weather in Paris",
                    "limit": 5,
                    "ratio": 0.5,
                    "safe": True,
                    "tags": ["a", "b"],
                    "filters": {"unit": "c"},
                },
            },
        )

        test_case = (
            '<atem:invoke name="write">\n'
            '<atem:parameter name="content">line 1\n  </atem:invoke>\n"quoted" line\n'
            "</atem:parameter>\n</atem:invoke>"
        )
        tool_call = muse_spark.parse_tool_call(test_case, None)
        self.assertEqual(
            tool_call,
            {
                "name": "write",
                "arguments": {"content": 'line 1\n  </atem:invoke>\n"quoted" line'},
            },
        )

        # Any name without a double quote, also after another attribute.
        test_case = (
            '<atem:invoke name="f">\n'
            '<atem:parameter name="a:b">1</atem:parameter>\n'
            '<atem:parameter type="text" name="max tokens">two words</atem:parameter>\n'
            "</atem:invoke>"
        )
        self.assertEqual(
            muse_spark.parse_tool_call(test_case, None),
            {"name": "f", "arguments": {"a:b": 1, "max tokens": "two words"}},
        )

        test_case = (
            '<atem:invoke name="get_time">\n'
            '<atem:parameter name="city">Paris</atem:parameter>\n'
            "</atem:invoke>\n"
            '<atem:invoke name="clock.now">\n</atem:invoke>\n'
        )
        self.assertEqual(
            muse_spark.parse_tool_call(test_case, None),
            [
                {"name": "get_time", "arguments": {"city": "Paris"}},
                {"name": "clock.now", "arguments": {}},
            ],
        )

        with self.assertRaises(ValueError):
            muse_spark.parse_tool_call("no call here", None)

    def test_qwen3_coder_iso_date(self):
        """Qwen3 coder parser should not crash on ISO 8601 dates."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "schedule",
                    "description": "Schedule a task",
                    "parameters": {
                        "type": "object",
                        "required": ["name", "deadline"],
                        "properties": {
                            "name": {"type": "string"},
                            "deadline": {"type": "string"},
                        },
                    },
                },
            }
        ]
        test_case = (
            "<function=schedule>\n"
            "<parameter=name>\n"
            "deploy\n"
            "</parameter>\n"
            "<parameter=deadline>\n"
            "2025-06-15T10:30:00Z\n"
            "</parameter>\n"
            "</function>"
        )
        tool_calls = qwen3_coder.parse_tool_call(test_case, tools)
        # parse_tool_call returns dict, not list
        self.assertEqual(tool_calls["name"], "schedule")
        self.assertEqual(tool_calls["arguments"]["name"], "deploy")
        self.assertEqual(tool_calls["arguments"]["deadline"], "2025-06-15T10:30:00Z")

    def test_qwen3_coder_partial_number(self):
        """Qwen3 coder parser should handle partial number-like strings."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "log",
                    "description": "Log a message",
                    "parameters": {
                        "type": "object",
                        "required": ["msg"],
                        "properties": {
                            "msg": {"type": "string"},
                        },
                    },
                },
            }
        ]
        test_case = (
            "<function=log>\n"
            "<parameter=msg>\n"
            "version 3.10.5-beta\n"
            "</parameter>\n"
            "</function>"
        )
        tool_calls = qwen3_coder.parse_tool_call(test_case, tools)
        # parse_tool_call returns dict, not list
        self.assertEqual(tool_calls["arguments"]["msg"], "version 3.10.5-beta")

    def test_qwen3_coder_missing_function_tag_close(self):
        """Recover the function name when the model drops the ">" after it."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_current_time",
                    "description": "Get the current time",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        # Missing ">" after the name plus an orphan "</parameter>"
        test_case = "<function=get_current_time\n</parameter>\n</function>"
        tool_call = qwen3_coder.parse_tool_call(test_case, tools)
        self.assertEqual(tool_call["name"], "get_current_time")
        self.assertEqual(tool_call["arguments"], {})

    def test_qwen3_coder_missing_parameter_tag_close(self):
        """Recover the parameter name when the model drops the ">" after it."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "required": ["path"],
                        "properties": {"path": {"type": "string"}},
                    },
                },
            }
        ]
        # Missing ">" after the parameter name
        test_case = (
            "<function=read_file>\n"
            "<parameter=path\n"
            "/etc/hosts\n"
            "</parameter>\n"
            "</function>"
        )
        tool_call = qwen3_coder.parse_tool_call(test_case, tools)
        self.assertEqual(tool_call["name"], "read_file")
        self.assertEqual(tool_call["arguments"]["path"], "/etc/hosts")

        # A ">" later in the value must not be mistaken for the name's
        test_case = (
            "<function=read_file>\n"
            "<parameter=path\n"
            "a>b\n"
            "</parameter>\n"
            "</function>"
        )
        tool_call = qwen3_coder.parse_tool_call(test_case, tools)
        self.assertEqual(tool_call["arguments"], {"path": "a>b"})


if __name__ == "__main__":
    unittest.main()
