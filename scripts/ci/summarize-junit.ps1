# Read JUnit as data only; never execute test messages or infer a root cause.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$ResultsDirectory)
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $ResultsDirectory | Out-Null
$result = [ordered]@{ schemaVersion = 1; status = 'missing'; counts = $null; failures = @(); omittedFailures = 0 }
$report = Join-Path $ResultsDirectory 'results.xml'
if (Test-Path $report) {
    $reader = $null
    try {
        $settings = [System.Xml.XmlReaderSettings]::new()
        $settings.DtdProcessing = [System.Xml.DtdProcessing]::Prohibit
        $settings.XmlResolver = $null
        $settings.MaxCharactersInDocument = 50MB
        $reader = [System.Xml.XmlReader]::Create($report, $settings)
        $document = [System.Xml.XmlDocument]::new()
        $document.XmlResolver = $null
        $document.Load($reader)
        if ($document.DocumentElement.LocalName -notin @('testsuite', 'testsuites')) { throw 'Unexpected root' }
        $counts = [ordered]@{total=0; passed=0; failed=0; errors=0; skipped=0}
        foreach ($case in $document.SelectNodes('//testcase')) {
            $counts.total++
            $failure = $case.SelectSingleNode('failure|error')
            if ($null -ne $failure) {
                if ($failure.Name -eq 'error') { $counts.errors++ } else { $counts.failed++ }
                if ($result.failures.Count -lt 20) {
                    $name = $case.GetAttribute('name')
                    $class = $case.GetAttribute('classname')
                    $result.failures += [ordered]@{
                        name = $name.Substring(0, [Math]::Min(500, $name.Length))
                        classname = $class.Substring(0, [Math]::Min(500, $class.Length))
                        kind = $failure.Name
                    }
                } else { $result.omittedFailures++ }
            } elseif ($null -ne $case.SelectSingleNode('skipped')) { $counts.skipped++ }
            else { $counts.passed++ }
        }
        $result.status = 'parsed'
        $result.counts = $counts
    } catch {
        $result.status = 'invalid'
        $result.counts = $null
        $result.failures = @()
        $result.omittedFailures = 0
    } finally { if ($null -ne $reader) { $reader.Dispose() } }
}
$result | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $ResultsDirectory 'diagnosis.json') -Encoding utf8
if ($env:GITHUB_STEP_SUMMARY) {
    $lines = @('', '### JUnit diagnostics', '', "Report status: **$($result.status)**")
    if ($result.status -eq 'parsed') {
        $c = $result.counts
        $lines += "Tests: $($c.total); passed: $($c.passed); failures: $($c.failed); errors: $($c.errors); skipped: $($c.skipped)."
        foreach ($item in $result.failures) {
            $label = [System.Net.WebUtility]::HtmlEncode("$($item.classname)::$($item.name)")
            $lines += "<pre>$label</pre>"
        }
        $lines += "Additional failure entries omitted: $($result.omittedFailures)."
    }
    $lines += 'Diagnostic counts do not override the pytest exit status. See the artifact for full JUnit details.'
    $lines | Add-Content $env:GITHUB_STEP_SUMMARY
}
